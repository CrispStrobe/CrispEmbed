// ocr_detect.cpp — DBNet text detection via ggml.
//
// Architecture: ResNet-18 backbone + FPNC neck + DBHead (prob branch only).
// All BatchNorm is pre-folded into Conv by the converter, so runtime is
// just Conv → ReLU → repeat, plus ConvTranspose2d in the head.
//
// Weight tensor naming convention (from convert-dbnet-to-gguf.py):
//   det.backbone.stem.conv.{weight,bias}
//   det.backbone.stage{S}.block{B}.conv{1,2}.{weight,bias}
//   det.backbone.stage{S}.block{B}.downsample.{weight,bias}
//   det.neck.lateral{i}.weight
//   det.neck.smooth{i}.{weight,bias}
//   det.head.conv1.{weight,bias}
//   det.head.deconv1.{weight,bias}
//   det.head.deconv2.{weight,bias}

#include "ocr_detect.h"
#include "core/gguf_loader.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "core/gpu_backend_pref.h"
#include "gguf.h"
#include "core/env_gate.h"

// stb_image declarations (implementation lives in image_preprocess.cpp)
extern "C" {
typedef unsigned char stbi_uc;
stbi_uc * stbi_load(char const * filename, int * x, int * y, int * channels_in_file, int desired_channels);
void stbi_image_free(void * retval_from_stbi_load);
}

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace ocr_detect {

// ---------------------------------------------------------------------------
// Weight structures
// ---------------------------------------------------------------------------

struct conv_layer {
    ggml_tensor * w = nullptr; // [KW, KH, IC, OC] in ggml layout
    ggml_tensor * b = nullptr; // [OC]
};

struct basic_block {
    conv_layer conv1;      // 3×3
    conv_layer conv2;      // 3×3
    conv_layer downsample; // 1×1 (only if stride > 1 or channel change)
};

struct context {
    // Backbone: ResNet-18
    conv_layer stem;          // 7×7, stride 2
    basic_block stages[4][2]; // 4 stages × 2 blocks

    // Neck: FPNC
    conv_layer lateral[4];  // 1×1 convs
    conv_layer smooth[4];   // 3×3 convs
    conv_layer neck_output; // optional 3×3 reduce conv

    // Head: probability branch
    conv_layer head_conv1;   // 3×3 (256→64)
    conv_layer head_deconv1; // ConvTranspose2d (64→64, k=2, s=2)
    conv_layer head_deconv2; // ConvTranspose2d (64→1, k=2, s=2)

    // Preprocessing constants
    float img_mean[3] = { 123.675f, 116.28f, 103.53f };
    float img_std[3] = { 58.395f, 57.12f, 57.375f };
    int pad_divisor = 32;

    // Experimental direct convolution path.  The default im2col path remains
    // the compatibility baseline until tensor and box parity are confirmed.
    bool direct_conv = false;

    // Post-processing defaults
    float prob_thresh = 0.3f;
    float box_thresh = 0.5f;
    float unclip_ratio = 1.5f;
    int min_area = 10;

    // Backend
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t galloc = nullptr;
    core_gguf::WeightLoad wl;
    int n_threads = 1;

    // Last prob map (for debugging)
    std::vector<float> last_prob_map;
    int last_prob_h = 0, last_prob_w = 0;
    std::unordered_map<std::string, std::vector<float>> last_intermediates;
    std::vector<uint8_t> graph_buf;
    ggml_context * graph_ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * graph_input = nullptr;
    ggml_tensor * graph_prob = nullptr;
    std::vector<std::pair<std::string, ggml_tensor *>> graph_taps;
    int graph_h = 0, graph_w = 0;
    bool capture_intermediates = false;

    bool bench = false;
};

static ggml_tensor * detector_conv2d(ggml_context * g, ggml_tensor * w, ggml_tensor * x, int stride, int pad,
                                     bool direct) {
    return direct ? ggml_conv_2d_direct(g, w, x, stride, stride, pad, pad, 1, 1)
                  : ggml_conv_2d(g, w, x, stride, stride, pad, pad, 1, 1);
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

bool load(context ** out, const char * path, int n_threads) {
    auto * ctx = new context();
    *out = ctx;
    ctx->n_threads = n_threads;

    // Read metadata
    gguf_context * g = core_gguf::open_metadata(path);
    if (!g) {
        fprintf(stderr, "ocr_detect: cannot open %s\n", path);
        return false;
    }

    auto f32_val = [&](const char * k, float d) -> float {
        int64_t i = gguf_find_key(g, k);
        return i >= 0 ? gguf_get_val_f32(g, i) : d;
    };
    auto u32_val = [&](const char * k, int d) -> int {
        int64_t i = gguf_find_key(g, k);
        return i >= 0 ? (int)gguf_get_val_u32(g, i) : d;
    };

    ctx->pad_divisor = u32_val("dbnet.pad_divisor", 32);
    ctx->prob_thresh = f32_val("dbnet.prob_threshold", 0.3f);
    ctx->box_thresh = f32_val("dbnet.box_threshold", 0.5f);
    ctx->unclip_ratio = f32_val("dbnet.unclip_ratio", 1.5f);
    ctx->min_area = u32_val("dbnet.min_area", 10);

    // Read image mean/std arrays if present
    auto read_f32_array = [&](const char * k, float * dst, int n) {
        int64_t i = gguf_find_key(g, k);
        if (i < 0) return;
        int arr_n = (int)gguf_get_arr_n(g, i);
        const float * data = (const float *)gguf_get_arr_data(g, i);
        for (int j = 0; j < std::min(arr_n, n); j++) {
            dst[j] = data[j];
        }
    };
    read_f32_array("dbnet.image_mean", ctx->img_mean, 3);
    read_f32_array("dbnet.image_std", ctx->img_std, 3);

    core_gguf::free_metadata(g);

    const bool ocr_det_debug = core_env::on("OCR_DETECT_DEBUG");
    if (ocr_det_debug) {
        fprintf(stderr, "ocr_detect: loading %s\n", path);
        fprintf(stderr, "  prob_thresh=%.2f box_thresh=%.2f unclip=%.2f\n", ctx->prob_thresh, ctx->box_thresh,
                ctx->unclip_ratio);
    }

    // Backend selection. DBNet is a tiny (~7 MB) but conv-heavy net: its
    // forward is dominated by Conv2d / ConvTranspose2d at large spatial
    // resolution, and those kernels are dramatically slower on Metal than on
    // CPU (measured ~139 s GPU vs ~10 s CPU graph-compute on an M1 for a 1472×736
    // prob map). The per-box TrOCR recognizer — not detection — is the
    // pipeline's real cost. So default to CPU (issue #25): it is both faster and
    // sidesteps the Metal "unsupported op 'CPY'" k-quant dequant path entirely.
    //
    // The GPU path is still correct (k-quant weights are dequantized via
    // get_rows, which Metal supports — see dequant_rows_f32) and can be opted
    // into with OCR_DETECT_USE_GPU=1, e.g. for benchmarking or a future faster
    // conv-transpose kernel. OCR_DETECT_FORCE_CPU=1 forces CPU and overrides it.
    //
    // Round N+4 (mirrors the ppocrv6_det O11 flip): the Metal verdict is NOT
    // the CUDA verdict — det-only DBNet on CUDA is ~6x with box-equivalent
    // output (Δ≤1.0px, 0 unmatched, deterministic; conv-ab v3+v4) and the
    // dbnet+TrOCR decoded-text roundtrip passed on CUDA (dbnet-rt kernel).
    // So the default is per-backend-kind: a CUDA device present => det
    // computes on the GPU; Metal/CPU-only boxes keep the CPU default above.
    // OCR_DETECT_USE_GPU=0 forces CPU, =1 forces the GPU path (either kind);
    // unset = the per-kind default.
    // Vulkan stays on the CPU default: on a discrete RTX A1000 via Vulkan
    // (15 Dec 2026, DBNet ic15 + Tesseract deu, 13 benchmark pages) the GPU
    // detector matched the CPU text (mean CER 0.197 both) but was slower
    // (median 3.17 vs 2.69 s/page) and took 804 MB VRAM.
    bool force_cpu = (getenv("OCR_DETECT_FORCE_CPU") && atoi(getenv("OCR_DETECT_FORCE_CPU")));
    auto cuda_device_present = [] {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
            const char * n = ggml_backend_dev_name(dev);
            if (n && (n[0] == 'C' || n[0] == 'c') && (n[1] == 'U' || n[1] == 'u')) return true; // "CUDA0"
        }
        return false;
    };
    bool use_gpu;
    if (const char * eg = getenv("OCR_DETECT_USE_GPU"); eg && eg[0]) {
        use_gpu = atoi(eg) != 0;
    } else {
        use_gpu = cuda_device_present();
    }
    ctx->backend = (use_gpu && !force_cpu) ? crispasr_init_gpu_backend_shared() : ggml_backend_cpu_init();
    if (!ctx->backend) ctx->backend = ggml_backend_cpu_init();
    if (ggml_backend_is_cpu(ctx->backend)) ggml_backend_cpu_set_n_threads(ctx->backend, n_threads);

    if (!core_gguf::load_weights(path, ctx->backend, "det", ctx->wl)) {
        fprintf(stderr, "ocr_detect: failed to load weights\n");
        return false;
    }

    auto get = [&](const std::string & name) -> ggml_tensor * {
        auto it = ctx->wl.tensors.find(name);
        return it != ctx->wl.tensors.end() ? it->second : nullptr;
    };

    auto load_conv = [&](conv_layer & cl, const std::string & prefix) {
        // Tensor names in GGUF include "det." prefix from converter
        cl.w = get("det." + prefix + ".weight");
        cl.b = get("det." + prefix + ".bias");
    };

    // Stem
    load_conv(ctx->stem, "backbone.stem.conv");

    // Stages
    for (int s = 0; s < 4; s++) {
        for (int b = 0; b < 2; b++) {
            auto pfx = "backbone.stage" + std::to_string(s) + ".block" + std::to_string(b);
            load_conv(ctx->stages[s][b].conv1, pfx + ".conv1");
            load_conv(ctx->stages[s][b].conv2, pfx + ".conv2");
            load_conv(ctx->stages[s][b].downsample, pfx + ".downsample");
        }
    }

    // Neck
    for (int i = 0; i < 4; i++) {
        load_conv(ctx->lateral[i], "neck.lateral" + std::to_string(i));
        load_conv(ctx->smooth[i], "neck.smooth" + std::to_string(i));
    }
    load_conv(ctx->neck_output, "neck.output");

    // Head
    load_conv(ctx->head_conv1, "head.conv1");
    load_conv(ctx->head_deconv1, "head.deconv1");
    load_conv(ctx->head_deconv2, "head.deconv2");

    // Verify critical weights
    if (!ctx->stem.w) {
        fprintf(stderr, "ocr_detect: missing stem conv\n");
        return false;
    }
    if (!ctx->head_deconv2.w) {
        fprintf(stderr, "ocr_detect: missing head deconv2\n");
        return false;
    }

    ctx->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));

    if (ocr_det_debug) fprintf(stderr, "ocr_detect: loaded %zu tensors\n", ctx->wl.tensors.size());
    ctx->bench = core_env::on("CRISPEMBED_OCR_DETECT_BENCH");
    ctx->capture_intermediates = core_env::on("OCR_DETECT_CAPTURE_TAPS");
    ctx->direct_conv = core_env::on("OCR_DETECT_DIRECT_CONV");
    return true;
}

// ---------------------------------------------------------------------------
// Graph building helpers
// ---------------------------------------------------------------------------

// Dequantize a 2D-flattened quantized weight [rows*?, n_rows] to contiguous F32.
//
// We must NOT use ggml_cast() here: ggml_cast emits a CPY node, and the Metal
// backend has no cpy kernel for k-quant source types (Q4_K/Q5_K/...) — only
// Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 — so a Q4_K weight aborts with
// "unsupported op 'CPY'" (issue #25). ggml_get_rows, by contrast, is supported
// on Metal for every quant type and dequantizes to F32. We select all rows in
// order (identity dequant) using an index vector generated in-graph via
// arange+cast (F32->I32 cpy is Metal-supported), so no extra graph input is
// needed. On CPU this path is equally correct.
static ggml_tensor * dequant_rows_f32(ggml_context * g, ggml_tensor * w) {
    int64_t n_rows = w->ne[1]; // ne[1] = number of rows get_rows selects along
    ggml_tensor * idx = ggml_cast(g, ggml_arange(g, 0.0f, (float)n_rows, 1.0f), GGML_TYPE_I32);
    return ggml_get_rows(g, w, idx); // -> contiguous F32 [w->ne[0], n_rows]
}

// Prepare a conv weight for ggml_conv_2d: handle 2D-flattened quantized
// weights and cast to F16 (required by ggml_conv_2d).
static ggml_tensor * prep_conv_weight(ggml_context * g, ggml_tensor * w, int IC, int KH, int KW, bool direct = false) {
    if (!w) return nullptr;
    if (ggml_n_dims(w) == 2) {
        // Flattened: [IC*KH*KW, OC] — dequant + reshape
        if (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16) {
            w = dequant_rows_f32(g, w);
        }
        int64_t OC = w->ne[1];
        w = ggml_reshape_4d(g, w, KW, KH, IC, OC);
    }
    if (direct) {
        if (w->type != GGML_TYPE_F32) w = ggml_cast(g, w, GGML_TYPE_F32);
    } else if (w->type != GGML_TYPE_F16) {
        w = ggml_cast(g, w, GGML_TYPE_F16);
    }
    return w;
}

// Conv2D + optional bias + ReLU
static ggml_tensor * conv_bias_relu(ggml_context * g, ggml_tensor * x, const conv_layer & cl, int IC, int KH, int KW,
                                    int stride, int pad, bool relu, bool direct) {
    ggml_tensor * w = prep_conv_weight(g, cl.w, IC, KH, KW, direct);
    x = detector_conv2d(g, w, x, stride, pad, direct);

    if (cl.b) {
        int OC = (int)cl.b->ne[0];
        ggml_tensor * bias = ggml_reshape_3d(g, cl.b, 1, 1, OC);
        x = ggml_add(g, x, bias);
    }

    if (relu) {
        x = ggml_relu(g, x);
    }

    return x;
}

// ResNet BasicBlock: conv1(3×3) + relu + conv2(3×3) + shortcut + relu
static ggml_tensor * basic_block_fwd(ggml_context * g, ggml_tensor * x, const basic_block & blk, int in_ch, int out_ch,
                                     int stride, bool direct) {
    ggml_tensor * identity = x;

    // conv1: 3×3, stride, pad=1
    ggml_tensor * out = conv_bias_relu(g, x, blk.conv1, in_ch, 3, 3, stride, 1, /*relu=*/true, direct);

    // conv2: 3×3, stride=1, pad=1, NO relu (applied after residual)
    out = conv_bias_relu(g, out, blk.conv2, out_ch, 3, 3, 1, 1, /*relu=*/false, direct);

    // Downsample shortcut if present
    if (blk.downsample.w) {
        identity = conv_bias_relu(g, x, blk.downsample, in_ch, 1, 1, stride, 0, /*relu=*/false, direct);
    }

    // Residual + ReLU
    out = ggml_add(g, out, identity);
    out = ggml_relu(g, out);
    return out;
}

// Bilinear upsample 2D feature map to target size.
// ggml has ggml_upscale which does nearest-neighbor. For bilinear, we'd
// need ggml_interpolate or manual implementation. For now, use upscale
// (nearest) which is acceptable for detection quality.
static ggml_tensor * upsample_to(ggml_context * g, ggml_tensor * x, int target_w, int target_h) {
    // x is [W, H, C] in ggml layout
    int cur_w = (int)x->ne[0];
    int cur_h = (int)x->ne[1];
    if (cur_w == target_w && cur_h == target_h) return x;

    // Use ggml_interpolate (bilinear to match PyTorch's F.interpolate)
    int C = (int)x->ne[2];
    return ggml_interpolate(g, x, target_w, target_h, C, 1, GGML_SCALE_MODE_BILINEAR);
}

// Prepare a ConvTranspose2d weight for ggml_conv_transpose_2d_p0.
// PyTorch layout: (IC, OC, KH, KW) → flattened (IC, OC*KH*KW)
// ggml expects: [KW, KH, OC, IC] (ne[3]=IC, ne[2]=OC)
static ggml_tensor * prep_deconv_weight(ggml_context * g, ggml_tensor * w, int OC, int KH, int KW) {
    if (!w) return nullptr;
    if (ggml_n_dims(w) == 2) {
        // Flattened: ne[0]=OC*KH*KW, ne[1]=IC
        if (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16) {
            w = dequant_rows_f32(g, w); // get_rows: Metal-safe k-quant dequant
        }
        int64_t IC = w->ne[1];
        w = ggml_reshape_4d(g, w, KW, KH, OC, IC);
    }
    if (w->type != GGML_TYPE_F16) {
        w = ggml_cast(g, w, GGML_TYPE_F16);
    }
    return w;
}

// ConvTranspose2d: implemented as ggml_conv_transpose_2d_p0
// OC = output channels of the deconv (= ne[2] of the kernel in ggml)
static ggml_tensor * conv_transpose_bias_relu(ggml_context * g, ggml_tensor * x, const conv_layer & cl, int OC, int KH,
                                              int KW, int stride, bool relu) {
    ggml_tensor * w = prep_deconv_weight(g, cl.w, OC, KH, KW);
    // GPU audit 2026-11-01: CRISPEMBED_DBNET_DECONV_MATMUL=1 (value-parsed,
    // default off) rewrites the non-overlapping case (kernel == stride, as in
    // both DBNet head deconvs) as one mul_mat per kernel row plus a concat:
    //   out[x*KW+kw, y*KH+kh, oc] = sum_ic in[x, y, ic] * w[kw, kh, oc, ic]
    // ggml-metal's conv_transpose_2d kernel loops over the whole input for
    // every output pixel, which is what made Metal DBNet ~14x slower than CPU
    // (issue #25); mul_mat is the GEMM it is good at. Same math, so the
    // default path is untouched and both stay selectable for A/B.
    static const bool deconv_matmul = core_env::on("CRISPEMBED_DBNET_DECONV_MATMUL");
    if (deconv_matmul && KH == stride && KW == stride && x->ne[3] == 1) {
        const int64_t W = x->ne[0], H = x->ne[1], IC = x->ne[2];
        GGML_ASSERT(w->ne[0] == KW && w->ne[1] == KH && w->ne[2] == OC && w->ne[3] == IC);
        // [W, H, IC] -> [IC, W*H]
        ggml_tensor * xs = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, x, 1, 2, 0, 3)), IC, W * H);
        ggml_tensor * rows = nullptr;
        for (int kh = 0; kh < KH; ++kh) {
            // kernel row kh: [KW, OC, IC] -> [IC, KW*OC]
            ggml_tensor * wk = ggml_view_3d(g, w, KW, OC, IC, w->nb[2], w->nb[3], (size_t)kh * w->nb[1]);
            wk = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, ggml_cont(g, wk), KW * OC, IC)));
            ggml_tensor * y = ggml_mul_mat(g, wk, xs);        // [KW*OC, W*H]
            y = ggml_reshape_4d(g, y, KW, OC, W, H);          // kw, oc, x, y
            y = ggml_cont(g, ggml_permute(g, y, 0, 3, 1, 2)); // kw, x, y, oc
            y = ggml_reshape_4d(g, y, KW * W, 1, H, OC);      // ox, 1, y, oc
            rows = rows ? ggml_concat(g, rows, y, 1) : y;     // ox, kh, y, oc
        }
        x = ggml_reshape_4d(g, rows, KW * W, KH * H, OC, 1);
    } else {
        // ggml_conv_transpose_2d_p0(kernel, input, stride)
        // kernel: [KW, KH, OC, IC], input: [W, H, IC, 1]
        x = ggml_conv_transpose_2d_p0(g, w, x, stride);
    }

    if (cl.b) {
        int OC = (int)cl.b->ne[0];
        ggml_tensor * bias = ggml_reshape_3d(g, cl.b, 1, 1, OC);
        x = ggml_add(g, x, bias);
    }

    if (relu) {
        x = ggml_relu(g, x);
    }

    return x;
}

// Sigmoid: 1 / (1 + exp(-x))
static ggml_tensor * sigmoid_op(ggml_context * g, ggml_tensor * x) {
    return ggml_sigmoid(g, x);
}

// ---------------------------------------------------------------------------
// Forward pass: ResNet-18 + FPNC + DBHead
// ---------------------------------------------------------------------------

// Run the full detection graph and return the probability map.
// pixels: [3, H, W] CHW float32, already preprocessed.
// Returns prob_map as [H, W] in [0, 1].
static std::vector<float> forward(context * ctx, const float * pixels, int H, int W, bool checked = false) {
    if (!ctx->graph_ctx || ctx->graph_h != H || ctx->graph_w != W) {
        if (ctx->graph_ctx) ggml_free(ctx->graph_ctx);
        ctx->graph_ctx = nullptr;
        ctx->graph = nullptr;
        ctx->graph_input = nullptr;
        ctx->graph_prob = nullptr;
        // Estimate graph size: ~200 nodes for ResNet-18 + FPNC + head, plus
        // extra nodes for quantized-weight dequantization.
        const int max_nodes = 1024;
        const size_t buf_size =
            ggml_tensor_overhead() * (max_nodes + 100) + ggml_graph_overhead_custom(max_nodes, false);
        ctx->graph_buf.resize(buf_size);
        struct ggml_init_params p = { buf_size, ctx->graph_buf.data(), true };
        ctx->graph_ctx = ggml_init(p);
        if (!ctx->graph_ctx) return {};
        ctx->graph_h = H;
        ctx->graph_w = W;
        ggml_context * g = ctx->graph_ctx;

        // Input: [W, H, 3] in ggml layout (column-major: ne[0]=W, ne[1]=H, ne[2]=3)
        ggml_tensor * x = ggml_new_tensor_3d(g, GGML_TYPE_F32, W, H, 3);
        ggml_set_name(x, "input");
        ggml_set_input(x);
        ctx->graph_input = x;
        ctx->graph_taps.clear();

        // --- Backbone: ResNet-18 ---

        // Stem: conv1(7×7, s2, p3) + relu + maxpool(3, s2, p1)
        x = conv_bias_relu(g, x, ctx->stem, 3, 7, 7, 2, 3, true, ctx->direct_conv);
        x = ggml_pool_2d(g, x, GGML_OP_POOL_MAX, 3, 3, 2, 2, 1, 1);

        // Stage outputs for FPN
        ggml_tensor * stage_out[4];
        auto & taps = ctx->graph_taps;
        int stage_ch[4] = { 64, 128, 256, 512 };

        // Stage 0: 2 blocks, 64ch, no stride change
        x = basic_block_fwd(g, x, ctx->stages[0][0], 64, 64, 1, ctx->direct_conv);
        x = basic_block_fwd(g, x, ctx->stages[0][1], 64, 64, 1, ctx->direct_conv);
        stage_out[0] = x;
        taps.push_back({ "backbone_stage_0", x });

        // Stage 1: 2 blocks, 128ch, first block stride 2
        x = basic_block_fwd(g, x, ctx->stages[1][0], 64, 128, 2, ctx->direct_conv);
        x = basic_block_fwd(g, x, ctx->stages[1][1], 128, 128, 1, ctx->direct_conv);
        stage_out[1] = x;
        taps.push_back({ "backbone_stage_1", x });

        // Stage 2: 2 blocks, 256ch, first block stride 2
        x = basic_block_fwd(g, x, ctx->stages[2][0], 128, 256, 2, ctx->direct_conv);
        x = basic_block_fwd(g, x, ctx->stages[2][1], 256, 256, 1, ctx->direct_conv);
        stage_out[2] = x;
        taps.push_back({ "backbone_stage_2", x });

        // Stage 3: 2 blocks, 512ch, first block stride 2
        x = basic_block_fwd(g, x, ctx->stages[3][0], 256, 512, 2, ctx->direct_conv);
        x = basic_block_fwd(g, x, ctx->stages[3][1], 512, 512, 1, ctx->direct_conv);
        stage_out[3] = x;
        taps.push_back({ "backbone_stage_3", x });

        // --- Neck: FPNC ---

        // Lateral 1×1 convs (no bias, no relu in FPNC default)
        ggml_tensor * lat[4];
        for (int i = 0; i < 4; i++) {
            ggml_tensor * w = prep_conv_weight(g, ctx->lateral[i].w, stage_ch[i], 1, 1, ctx->direct_conv);
            lat[i] = detector_conv2d(g, w, stage_out[i], 1, 0, ctx->direct_conv);
            // Add bias if present
            if (ctx->lateral[i].b) {
                int OC = (int)ctx->lateral[i].b->ne[0];
                ggml_tensor * bias = ggml_reshape_3d(g, ctx->lateral[i].b, 1, 1, OC);
                lat[i] = ggml_add(g, lat[i], bias);
            }
            taps.push_back({ "neck_lateral_" + std::to_string(i), lat[i] });
        }

        // Top-down: add upsampled higher level to lower level
        for (int i = 3; i > 0; i--) {
            int target_w = (int)lat[i - 1]->ne[0];
            int target_h = (int)lat[i - 1]->ne[1];
            ggml_tensor * up = upsample_to(g, lat[i], target_w, target_h);
            lat[i - 1] = ggml_add(g, lat[i - 1], up);
        }

        // Smooth 3×3 convs (256→64, no relu in FPNC default)
        ggml_tensor * smoothed[4];
        for (int i = 0; i < 4; i++) {
            ggml_tensor * w = prep_conv_weight(g, ctx->smooth[i].w, 256, 3, 3, ctx->direct_conv);
            smoothed[i] = detector_conv2d(g, w, lat[i], 1, 1, ctx->direct_conv);
            if (ctx->smooth[i].b) {
                int OC = (int)ctx->smooth[i].b->ne[0];
                ggml_tensor * bias = ggml_reshape_3d(g, ctx->smooth[i].b, 1, 1, OC);
                smoothed[i] = ggml_add(g, smoothed[i], bias);
            }
            taps.push_back({ "neck_smooth_" + std::to_string(i), smoothed[i] });
        }

        // Upsample all to stage 0 resolution and concatenate
        int target_w = (int)smoothed[0]->ne[0];
        int target_h = (int)smoothed[0]->ne[1];
        for (int i = 1; i < 4; i++) {
            smoothed[i] = upsample_to(g, smoothed[i], target_w, target_h);
        }
        // Concat along channel dim: 4 × 64 = 256
        ggml_tensor * fused = ggml_concat(g, smoothed[0], smoothed[1], 2);
        fused = ggml_concat(g, fused, smoothed[2], 2);
        fused = ggml_concat(g, fused, smoothed[3], 2);
        taps.push_back({ "neck_fused", fused });

        // Optional output conv (if present in model)
        if (ctx->neck_output.w) {
            int fused_ch = (int)fused->ne[2];
            fused = conv_bias_relu(g, fused, ctx->neck_output, fused_ch, 3, 3, 1, 1, true, ctx->direct_conv);
        }

        // --- Head: probability branch ---

        // conv1: 3×3 (256→64) + relu (BN folded)
        int fused_ch = (int)fused->ne[2];
        x = conv_bias_relu(g, fused, ctx->head_conv1, fused_ch, 3, 3, 1, 1, true, ctx->direct_conv);
        taps.push_back({ "head_conv1", x });

        // deconv1: ConvTranspose2d (64→64, k=2, s=2) + relu (BN folded)
        // OC=64 (output channels of the deconv)
        x = conv_transpose_bias_relu(g, x, ctx->head_deconv1, 64, 2, 2, 2, true);
        taps.push_back({ "head_deconv1", x });

        // deconv2: ConvTranspose2d (64→1, k=2, s=2) — no relu
        // OC=1 (output channels of the deconv)
        x = conv_transpose_bias_relu(g, x, ctx->head_deconv2, 1, 2, 2, 2, false);

        // Sigmoid → probability map
        x = sigmoid_op(g, x);

        ggml_set_name(x, "prob_map");
        ggml_set_output(x);
        ctx->graph_prob = x;
        if (ctx->capture_intermediates) {
            for (const auto & tap : taps) ggml_set_output(tap.second);
        }

        // Build the persistent graph once for this input shape.
        ggml_cgraph * gf = ggml_new_graph_custom(g, max_nodes, false);
        ggml_build_forward_expand(gf, x);

        if (!ggml_gallocr_alloc_graph(ctx->galloc, gf)) {
            fprintf(stderr, "ocr_detect: graph allocation failed\n");
            ggml_free(g);
            ctx->graph_ctx = nullptr;
            ctx->graph_input = nullptr;
            ctx->graph_prob = nullptr;
            ctx->graph_taps.clear();
            return {};
        }
        ctx->graph = gf;
    }

    // Reuse the shape-keyed graph and its backend-resident allocations.
    ggml_cgraph * gf = ctx->graph;

    // Set input
    ggml_backend_tensor_set(ctx->graph_input, pixels, 0, 3 * H * W * sizeof(float));

    // Compute
    const auto status = ggml_backend_graph_compute(ctx->backend, gf);
    if (checked && status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ocr_detect: graph compute failed\n");
        return {};
    }

    // Read probability map
    ggml_tensor * prob = ctx->graph_prob;
    int prob_w = (int)prob->ne[0];
    int prob_h = (int)prob->ne[1];
    // prob shape: [W, H, 1] in ggml — read as flat [W*H]
    int prob_total = prob_w * prob_h;
    std::vector<float> prob_map(prob_total);
    ggml_backend_tensor_get(prob, prob_map.data(), 0, prob_total * sizeof(float));
    if (checked && !std::all_of(prob_map.begin(), prob_map.end(), [](float value) { return std::isfinite(value); })) {
        fprintf(stderr, "ocr_detect: nonfinite probability map\n");
        return {};
    }

    // Store for debugging
    ctx->last_prob_map = prob_map;
    ctx->last_prob_h = prob_h;
    ctx->last_prob_w = prob_w;

    ctx->last_intermediates.clear();
    if (ctx->capture_intermediates) {
        for (const auto & tap : ctx->graph_taps) {
            auto & dst = ctx->last_intermediates[tap.first];
            dst.resize((size_t)ggml_nelements(tap.second));
            ggml_backend_tensor_get(tap.second, dst.data(), 0, dst.size() * sizeof(float));
        }
        ctx->last_intermediates["prob_map_sigmoid"] = prob_map;
    }

    return prob_map;
}

// ---------------------------------------------------------------------------
// Post-processing: prob map → bounding boxes
// ---------------------------------------------------------------------------

// Contour tracing: extract the boundary pixels of a connected component
// using Moore neighborhood tracing (8-connected boundary following).
static std::vector<std::pair<int, int>> trace_contour(const uint8_t * binary, int w, int h, const int * labels,
                                                      int label, int start_x, int start_y) {
    std::vector<std::pair<int, int>> contour;
    // Moore neighborhood: 8 directions, starting from right
    const int dx[] = { 1, 1, 0, -1, -1, -1, 0, 1 };
    const int dy[] = { 0, 1, 1, 1, 0, -1, -1, -1 };

    int cx = start_x, cy = start_y;
    int dir = 0; // start looking right

    auto is_fg = [&](int x, int y) -> bool {
        if (x < 0 || x >= w || y < 0 || y >= h) return false;
        return labels[x + y * w] == label;
    };

    // Find start: leftmost pixel in topmost row of component
    // (already provided as start_x, start_y)
    int max_steps = w * h * 2; // safety limit
    do {
        contour.push_back({ cx, cy });
        // Look for next boundary pixel
        bool found = false;
        for (int i = 0; i < 8; i++) {
            int d = (dir + 6 + i) % 8; // start from dir-2 (backtrack)
            int nx = cx + dx[d], ny = cy + dy[d];
            if (is_fg(nx, ny)) {
                cx = nx;
                cy = ny;
                dir = d;
                found = true;
                break;
            }
        }
        if (!found) break;
        if (--max_steps <= 0) break;
    } while (cx != start_x || cy != start_y || contour.size() < 3);

    return contour;
}

// Compute minimum-area bounding rectangle for a set of points.
// Uses the rotating calipers algorithm on the convex hull.
// Returns center (cx,cy), size (w,h), angle in degrees.
struct min_rect {
    float cx, cy, w, h, angle;
};

static min_rect min_area_rect(const std::vector<std::pair<int, int>> & pts) {
    min_rect r = { 0, 0, 0, 0, 0 };
    if (pts.size() < 3) {
        if (!pts.empty()) {
            int mnx = pts[0].first, mxx = mnx, mny = pts[0].second, mxy = mny;
            for (auto & p : pts) {
                if (p.first < mnx) mnx = p.first;
                if (p.first > mxx) mxx = p.first;
                if (p.second < mny) mny = p.second;
                if (p.second > mxy) mxy = p.second;
            }
            r.cx = (mnx + mxx) / 2.0f;
            r.cy = (mny + mxy) / 2.0f;
            r.w = (float)(mxx - mnx + 1);
            r.h = (float)(mxy - mny + 1);
        }
        return r;
    }

    // Convex hull (Andrew's monotone chain)
    auto pts_sorted = pts;
    std::sort(pts_sorted.begin(), pts_sorted.end());
    std::vector<std::pair<int, int>> hull;
    // Lower hull
    for (auto & p : pts_sorted) {
        while (hull.size() >= 2) {
            auto & a = hull[hull.size() - 2];
            auto & b = hull[hull.size() - 1];
            long cross =
                (long)(b.first - a.first) * (p.second - a.second) - (long)(b.second - a.second) * (p.first - a.first);
            if (cross <= 0)
                hull.pop_back();
            else
                break;
        }
        hull.push_back(p);
    }
    // Upper hull
    int lower_size = (int)hull.size();
    for (int i = (int)pts_sorted.size() - 2; i >= 0; i--) {
        auto & p = pts_sorted[i];
        while ((int)hull.size() > lower_size) {
            auto & a = hull[hull.size() - 2];
            auto & b = hull[hull.size() - 1];
            long cross =
                (long)(b.first - a.first) * (p.second - a.second) - (long)(b.second - a.second) * (p.first - a.first);
            if (cross <= 0)
                hull.pop_back();
            else
                break;
        }
        hull.push_back(p);
    }
    hull.pop_back(); // remove duplicate last point

    if (hull.size() < 3) {
        // Degenerate — use axis-aligned bbox
        int mnx = hull[0].first, mxx = mnx, mny = hull[0].second, mxy = mny;
        for (auto & p : hull) {
            if (p.first < mnx) mnx = p.first;
            if (p.first > mxx) mxx = p.first;
            if (p.second < mny) mny = p.second;
            if (p.second > mxy) mxy = p.second;
        }
        r.cx = (mnx + mxx) / 2.0f;
        r.cy = (mny + mxy) / 2.0f;
        r.w = (float)(mxx - mnx + 1);
        r.h = (float)(mxy - mny + 1);
        return r;
    }

    // Rotating calipers: try each hull edge as base, find min-area rectangle
    float min_area = 1e30f;
    int n = (int)hull.size();
    for (int i = 0; i < n; i++) {
        int j = (i + 1) % n;
        float ex = (float)(hull[j].first - hull[i].first);
        float ey = (float)(hull[j].second - hull[i].second);
        float len = sqrtf(ex * ex + ey * ey);
        if (len < 1e-6f) continue;
        ex /= len;
        ey /= len;
        // Project all hull points onto this edge direction and its perpendicular
        float min_proj = 1e30f, max_proj = -1e30f;
        float min_perp = 1e30f, max_perp = -1e30f;
        for (auto & p : hull) {
            float dx = (float)(p.first - hull[i].first);
            float dy = (float)(p.second - hull[i].second);
            float proj = dx * ex + dy * ey;
            float perp = -dx * ey + dy * ex;
            if (proj < min_proj) min_proj = proj;
            if (proj > max_proj) max_proj = proj;
            if (perp < min_perp) min_perp = perp;
            if (perp > max_perp) max_perp = perp;
        }
        float area = (max_proj - min_proj) * (max_perp - min_perp);
        if (area < min_area) {
            min_area = area;
            r.w = max_proj - min_proj;
            r.h = max_perp - min_perp;
            // Center in original coords
            float mid_proj = (min_proj + max_proj) / 2;
            float mid_perp = (min_perp + max_perp) / 2;
            r.cx = hull[i].first + mid_proj * ex - mid_perp * ey;
            r.cy = hull[i].second + mid_proj * ey + mid_perp * ex;
            r.angle = atan2f(ey, ex) * 180.0f / 3.14159265f;
        }
    }
    // Normalize: ensure w >= h (swap if needed, adjust angle)
    if (r.w < r.h) {
        std::swap(r.w, r.h);
        r.angle += 90.0f;
    }
    if (r.angle > 180.0f) r.angle -= 360.0f;
    if (r.angle < -180.0f) r.angle += 360.0f;
    return r;
}

// Score a box by averaging prob_map values inside the polygon.
// More accurate than scoring the entire bounding box (which includes
// background pixels between text and bbox edges).
static float score_polygon(const float * prob_map, int map_w, int map_h,
                           const std::vector<std::pair<int, int>> & contour, int min_x, int min_y, int max_x,
                           int max_y) {
    if (contour.empty()) return 0;
    const int n = (int)contour.size();
    float sum = 0;
    int count = 0;

    // The original ray-cast tested every bbox pixel against the FULL contour —
    // O(bbox_area * contour_len). On a degenerate component trace_contour can
    // emit a very long contour, so that product blew up to tens of seconds in
    // postprocess. The scanline form below computes each row's edge crossings
    // once (O(contour) per row), so a pixel's inside/outside is an upper_bound
    // over the sorted crossings — O(bbox_h*contour + bbox_area*log). It is
    // even-odd-identical to the per-pixel test (a pixel is inside iff an ODD
    // number of crossings lie strictly to its right, x < crossing_x), so the
    // box output is byte-identical. OCR_DETECT_SCALAR_SCORE=1 restores the old
    // per-pixel path for bisection.
    static const bool scalar_score = core_env::on("OCR_DETECT_SCALAR_SCORE");
    if (scalar_score) {
        for (int y = min_y; y <= max_y && y < map_h; y++) {
            for (int x = min_x; x <= max_x && x < map_w; x++) {
                int crossings = 0;
                for (int i = 0, j = n - 1; i < n; j = i++) {
                    int yi = contour[i].second, yj = contour[j].second;
                    int xi = contour[i].first, xj = contour[j].first;
                    if ((yi <= y && yj > y) || (yj <= y && yi > y)) {
                        float t = (float)(y - yi) / (yj - yi);
                        if (x < xi + t * (xj - xi)) crossings++;
                    }
                }
                if (crossings & 1) {
                    sum += prob_map[x + y * map_w];
                    count++;
                }
            }
        }
        return count > 0 ? sum / count : 0;
    }

    std::vector<float> xs; // edge-crossing x positions for the current row
    for (int y = min_y; y <= max_y && y < map_h; y++) {
        xs.clear();
        for (int i = 0, j = n - 1; i < n; j = i++) {
            int yi = contour[i].second, yj = contour[j].second;
            int xi = contour[i].first, xj = contour[j].first;
            if ((yi <= y && yj > y) || (yj <= y && yi > y)) {
                float t = (float)(y - yi) / (yj - yi);
                xs.push_back(xi + t * (xj - xi));
            }
        }
        if (xs.empty()) continue;
        std::sort(xs.begin(), xs.end());
        for (int x = min_x; x <= max_x && x < map_w; x++) {
            // crossings strictly to the right of x == #{c in xs : x < c}
            int crossings = (int)(xs.end() - std::upper_bound(xs.begin(), xs.end(), (float)x));
            if (crossings & 1) {
                sum += prob_map[x + y * map_w];
                count++;
            }
        }
    }
    return count > 0 ? sum / count : 0;
}

// Connected-component labeling + contour-based bounding box extraction.
static std::vector<text_box> extract_boxes(const float * prob_map, int map_w, int map_h, float prob_threshold,
                                           float box_threshold, float unclip_ratio, int min_area, float scale_x,
                                           float scale_y, int dilation, int max_candidates, score_mode scoring,
                                           bool score_undilated = false) {
    std::vector<text_box> results;
    const bool debug = core_env::on("OCR_DETECT_DEBUG");
    int component_count = 0;
    int area_pass_count = 0;
    int mean_pass_count = 0;
    float max_poly_score = 0.0f;

    // Binarize
    std::vector<uint8_t> binary(map_w * map_h, 0);
    for (int i = 0; i < map_w * map_h; i++) {
        // prob_map is [W, H] in ggml layout (column-major: prob_map[x + y*W])
        if (prob_map[i] > prob_threshold) binary[i] = 1;
    }

    // Pixels that passed prob_threshold before the morphology below. Upstream
    // PaddleOCR DBPostProcess (v2.7.0 ppocr/postprocess/db_postprocess.py,
    // __call__ L220-235, boxes_from_bitmap L130-135) dilates only the bitmap
    // it finds contours on and scores each box against `pred`; its default is
    // use_dilation=False (L39). Averaging the probability over dilation-only
    // pixels instead pulls a thin line's mean below box_threshold: a 5-row
    // subtitle line at 0.62 drops to 0.43 after a one-pixel ring is added.
    std::vector<uint8_t> seed;
    if (score_undilated && dilation > 0) seed = binary;

    // A one-pixel dilation closes the small gaps produced by text strokes and
    // is the inexpensive equivalent of the detector-side morphology used by
    // common DBNet pipelines. Keep it bounded: larger kernels tend to merge
    // adjacent lines and are better handled by the recognizer cropper.
    for (int pass = 0; pass < std::min(dilation, 2); pass++) {
        std::vector<uint8_t> expanded = binary;
        for (int y = 0; y < map_h; y++) {
            for (int x = 0; x < map_w; x++) {
                if (binary[x + y * map_w]) continue;
                for (int dy = -1; dy <= 1 && !expanded[x + y * map_w]; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx, ny = y + dy;
                        if (nx >= 0 && nx < map_w && ny >= 0 && ny < map_h && binary[nx + ny * map_w]) {
                            expanded[x + y * map_w] = 1;
                            break;
                        }
                    }
                }
            }
        }
        binary.swap(expanded);
    }

    // Flood-fill connected components
    std::vector<int> labels(map_w * map_h, 0);
    int next_label = 1;
    std::vector<int> stack;
    std::vector<std::pair<int, int>> boundary;

    for (int y = 0; y < map_h; y++) {
        for (int x = 0; x < map_w; x++) {
            int idx = x + y * map_w;
            if (binary[idx] && labels[idx] == 0) {
                component_count++;
                // BFS flood fill
                int label = next_label++;
                stack.clear();
                stack.push_back(idx);
                labels[idx] = label;

                float sum_prob = 0;
                int count = 0;
                float seed_sum = 0;
                int seed_count = 0;
                int min_x = x, max_x = x, min_y = y, max_y = y;
                boundary.clear();

                while (!stack.empty()) {
                    int cur = stack.back();
                    stack.pop_back();
                    int cx = cur % map_w;
                    int cy = cur / map_w;

                    sum_prob += prob_map[cur];
                    count++;
                    // Boundary pixels (a 4-neighbour outside the bitmap) carry
                    // the component's convex hull, which is all minAreaRect
                    // depends on.
                    if (scoring != score_mode::accurate &&
                        (cx == 0 || cy == 0 || cx == map_w - 1 || cy == map_h - 1 || !binary[cur - 1] ||
                         !binary[cur + 1] || !binary[cur - map_w] || !binary[cur + map_w]))
                        boundary.push_back({ cx, cy });
                    if (!seed.empty() && seed[cur]) {
                        seed_sum += prob_map[cur];
                        seed_count++;
                    }
                    if (cx < min_x) min_x = cx;
                    if (cx > max_x) max_x = cx;
                    if (cy < min_y) min_y = cy;
                    if (cy > max_y) max_y = cy;

                    // OpenCV's DBPostProcess findContours uses 8-connectivity
                    // for the binarized bitmap.  Four-connectivity splits
                    // diagonal stroke joins into separate native regions.
                    for (int d = 0; d < 8; d++) {
                        static constexpr int dx[] = { -1, 1, 0, 0, -1, -1, 1, 1 };
                        static constexpr int dy[] = { 0, 0, -1, 1, -1, 1, -1, 1 };
                        int nx = cx + dx[d], ny = cy + dy[d];
                        if (nx >= 0 && nx < map_w && ny >= 0 && ny < map_h) {
                            int ni = nx + ny * map_w;
                            if (binary[ni] && labels[ni] == 0) {
                                labels[ni] = label;
                                stack.push_back(ni);
                            }
                        }
                    }
                }

                // Filter by area
                if (count < min_area) continue;
                area_pass_count++;

                // Filter by mean score before the more expensive contour
                // score. This also avoids spending geometry time on noise.
                float mean_score = seed_count > 0 ? seed_sum / seed_count : sum_prob / count;
                if (mean_score < box_threshold) continue;
                mean_pass_count++;

                // Fast mode deliberately avoids contour tracing. The legacy
                // tracer is useful for accurate polygon scoring, but can
                // revisit a very large dilated component many times.
                std::vector<std::pair<int, int>> contour;
                if (scoring == score_mode::accurate) {
                    contour = trace_contour(binary.data(), map_w, map_h, labels.data(), label, min_x, min_y);
                } else {
                    // Fast mode skips the tracer but still needs the rotated
                    // geometry: PaddleOCR DBPostProcess.boxes_from_bitmap runs
                    // get_mini_boxes (cv2.minAreaRect) on every contour. With an
                    // empty contour every box fell back to the axis-aligned
                    // extent at angle 0, so a line tilted by 2.5 degrees was
                    // cropped as a band through three or four lines (14 Dec 2026:
                    // PP-OCRv6 tiny CER 0.651 on a 2.5-degree scan, 0.0012 on
                    // the same page deskewed).
                    // CRISPEMBED_OCR_DETECT_AXIS_BOXES=1 restores the old
                    // axis-aligned boxes for A/B runs.
                    static const bool axis_boxes = core_env::on("CRISPEMBED_OCR_DETECT_AXIS_BOXES");
                    if (!axis_boxes) contour.swap(boundary);
                }

                // A 4-connected component can have an isolated extreme pixel
                // that the contour tracer cannot continue from (for example
                // where a thin segmentation bridge meets a large blob). The
                // component itself is still valid; use its axis-aligned
                // extent and mean probability rather than discarding it.
                const bool degenerate_contour = contour.size() < 3;
                min_rect mr;
                if (!degenerate_contour) mr = min_area_rect(contour);
                // A fitted edge that moves by at most one pixel at either end
                // has little evidence for rotation. Keep the inclusive pixel
                // extent and component score together, as in the axis control.
                // Long lines retain even small tilts when the drift is resolved.
                bool use_extent = degenerate_contour;
                if (!use_extent && scoring == score_mode::fast_adaptive) {
                    const float rad = mr.angle * 3.14159265f / 180.0f;
                    const float drift = mr.w * std::min(fabsf(sinf(rad)), fabsf(cosf(rad)));
                    use_extent = drift <= 2.0f;
                }
                if (use_extent) {
                    mr.cx = (min_x + max_x) * 0.5f;
                    mr.cy = (min_y + max_y) * 0.5f;
                    mr.w = (float)(max_x - min_x + 1);
                    mr.h = (float)(max_y - min_y + 1);
                    mr.angle = 0.0f;
                }

                // Score against probability map.
                // PaddleOCR DBPostProcess.box_score_fast averages the
                // probability map inside the min-area box polygon, including
                // the background inside that box. Averaging only positive
                // component pixels makes native F16 maps over-emit small
                // fragments near box_thresh. For an axis-aligned box this is
                // the component's bounding box. score_undilated keeps its
                // thresholded-pixel mean (see the seed note above).
                float poly_score = mean_score;
                if (scoring != score_mode::accurate && !use_extent && !score_undilated) {
                    const float rad = mr.angle * 3.14159265f / 180.0f;
                    const float ca = cosf(rad), sa = sinf(rad);
                    const float hw = mr.w * 0.5f + 0.5f, hh = mr.h * 0.5f + 0.5f;
                    const float ext_x = fabsf(ca) * hw + fabsf(sa) * hh, ext_y = fabsf(sa) * hw + fabsf(ca) * hh;
                    const int x0 = std::max(0, (int)floorf(mr.cx - ext_x)),
                              x1 = std::min(map_w - 1, (int)ceilf(mr.cx + ext_x));
                    const int y0 = std::max(0, (int)floorf(mr.cy - ext_y)),
                              y1 = std::min(map_h - 1, (int)ceilf(mr.cy + ext_y));
                    double box_sum = 0.0;
                    int box_count = 0;
                    for (int yy = y0; yy <= y1; ++yy)
                        for (int xx = x0; xx <= x1; ++xx) {
                            const float dx = xx - mr.cx, dy = yy - mr.cy;
                            if (fabsf(dx * ca + dy * sa) > hw || fabsf(-dx * sa + dy * ca) > hh) continue;
                            box_sum += prob_map[xx + yy * map_w];
                            ++box_count;
                        }
                    if (box_count) poly_score = (float)(box_sum / box_count);
                } else if (scoring == score_mode::accurate && !degenerate_contour) {
                    poly_score = score_polygon(prob_map, map_w, map_h, contour, min_x, min_y, max_x, max_y);
                }
                if (poly_score > max_poly_score) max_poly_score = poly_score;
                if (debug && area_pass_count <= 8)
                    fprintf(stderr, "ocr_detect: component area=%d mean=%.4f contour=%zu poly=%.4f bbox=%dx%d\n", count,
                            mean_score, contour.size(), poly_score, max_x - min_x + 1, max_y - min_y + 1);
                if (poly_score < box_threshold) continue;

                // Apply unclip expansion
                float bw = mr.w, bh = mr.h;
                float perimeter = 2 * (bw + bh);
                float area = (float)count;
                float offset = area * unclip_ratio / perimeter;
                mr.w += 2 * offset;
                mr.h += 2 * offset;

                // Clamp to map bounds
                float half_w = mr.w / 2, half_h = mr.h / 2;
                float ang_rad = mr.angle * 3.14159265f / 180.0f;
                float cos_a = cosf(ang_rad), sin_a = sinf(ang_rad);

                text_box tb;
                // Compute axis-aligned bounding box of the rotated rectangle
                float abs_cw = fabsf(cos_a * half_w) + fabsf(sin_a * half_h);
                float abs_ch = fabsf(sin_a * half_w) + fabsf(cos_a * half_h);
                tb.x = std::max(0.0f, (mr.cx - abs_cw)) * scale_x;
                tb.y = std::max(0.0f, (mr.cy - abs_ch)) * scale_y;
                tb.w = std::min(2 * abs_cw, (float)map_w - (mr.cx - abs_cw)) * scale_x;
                tb.h = std::min(2 * abs_ch, (float)map_h - (mr.cy - abs_ch)) * scale_y;
                tb.score = poly_score;
                tb.angle = mr.angle;

                // Quad corners of the rotated rectangle
                float corners[4][2] = {
                    { -half_w, -half_h }, { half_w, -half_h }, { half_w, half_h }, { -half_w, half_h }
                };
                for (int c = 0; c < 4; c++) {
                    tb.qx[c] = (mr.cx + corners[c][0] * cos_a - corners[c][1] * sin_a) * scale_x;
                    tb.qy[c] = (mr.cy + corners[c][0] * sin_a + corners[c][1] * cos_a) * scale_y;
                }

                results.push_back(tb);
            }
        }
    }

    if (max_candidates > 0 && (int)results.size() > max_candidates) {
        std::partial_sort(results.begin(), results.begin() + max_candidates, results.end(),
                          [](const text_box & a, const text_box & b) { return a.score > b.score; });
        results.resize(max_candidates);
    }

    // Sort by y then x (reading order)
    std::sort(results.begin(), results.end(), [](const text_box & a, const text_box & b) {
        if (std::abs(a.y - b.y) > std::min(a.h, b.h) * 0.5f) return a.y < b.y;
        return a.x < b.x;
    });

    if (debug)
        fprintf(stderr, "ocr_detect: components=%d area_pass=%d mean_pass=%d max_poly=%.4f emitted=%zu\n",
                component_count, area_pass_count, mean_pass_count, max_poly_score, results.size());

    return results;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

std::vector<text_box> postprocess_probability_map(const float * prob_map, int map_h, int map_w, float prob_threshold,
                                                  float box_threshold, float unclip_ratio, int min_area, float scale_x,
                                                  float scale_y, int dilation, int max_candidates, score_mode scoring,
                                                  bool score_undilated) {
    if (!prob_map || map_h <= 0 || map_w <= 0) return {};
    return extract_boxes(prob_map, map_w, map_h, prob_threshold, box_threshold, unclip_ratio, min_area, scale_x,
                         scale_y, dilation, max_candidates, scoring, score_undilated);
}

static std::vector<text_box> detect_with_options(context * ctx, const float * pixels, int H, int W,
                                                 float prob_threshold, float box_threshold, float unclip_ratio,
                                                 int dilation, int max_candidates, score_mode scoring,
                                                 bool checked = false, bool score_undilated = false) {
    if (!ctx || !pixels) return {};

    const bool bench = ctx->bench;
    auto t_total = std::chrono::steady_clock::now();

    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> prob_map = forward(ctx, pixels, H, W, checked);
    if (bench)
        fprintf(stderr, "[ocr-detect-bench] graph compute: %.1f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    if (prob_map.empty()) return {};

    // The prob map may be at a different resolution than the input
    // (due to head deconvs restoring to input size).
    // Scale factor: prob_map coords → input pixel coords
    float scale_x = (float)W / ctx->last_prob_w;
    float scale_y = (float)H / ctx->last_prob_h;

    t0 = std::chrono::steady_clock::now();
    auto result =
        extract_boxes(prob_map.data(), ctx->last_prob_w, ctx->last_prob_h, prob_threshold, box_threshold, unclip_ratio,
                      ctx->min_area, scale_x, scale_y, dilation, max_candidates, scoring, score_undilated);
    if (bench)
        fprintf(stderr, "[ocr-detect-bench] postprocess: %.1f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());

    if (bench)
        fprintf(stderr, "[ocr-detect-bench] total: %.1f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total).count());

    return result;
}

std::vector<text_box> detect(context * ctx, const float * pixels, int H, int W, float prob_threshold,
                             float box_threshold, float unclip_ratio) {
    return detect_with_options(ctx, pixels, H, W, prob_threshold, box_threshold, unclip_ratio, 0, 0,
                               score_mode::accurate);
}

std::vector<text_box> detect_preprocessed_ex(context * ctx, const float * pixels, int H, int W,
                                             const detect_options & options) {
    return detect_with_options(ctx, pixels, H, W, options.prob_threshold, options.box_threshold, options.unclip_ratio,
                               options.dilation, options.max_candidates, options.scoring, false,
                               options.score_undilated);
}

detect_options rapid_defaults() {
    return {};
}

static std::vector<text_box> detect_rgb_impl(context * ctx, const uint8_t * raw, int img_w, int img_h, int img_c,
                                             const detect_options & options, bool checked) {
    if (!ctx || !raw || img_w <= 0 || img_h <= 0 || img_c <= 0 || options.target_short_side <= 0) return {};

    // Resize (keep aspect ratio, short side = target)
    float scale = (float)options.target_short_side / std::min(img_w, img_h);
    if (options.max_side > 0) {
        scale = std::min(scale, (float)options.max_side / std::max(img_w, img_h));
    }
    float max_upscale = options.max_upscale;
    if (const char * env = std::getenv("CRISPEMBED_OCR_DET_MAX_UPSCALE")) max_upscale = (float)atof(env);
    int upscale_floor = options.upscale_floor;
    if (const char * env = std::getenv("CRISPEMBED_OCR_DET_UPSCALE_FLOOR")) upscale_floor = atoi(env);
    // Only clamp once the source already resolves its text; a true thumbnail
    // still needs the enlargement to be detectable at all.
    if (max_upscale > 0.0f && std::min(img_w, img_h) >= upscale_floor) scale = std::min(scale, max_upscale);
    scale = std::max(scale, 1.0f / std::max(img_w, img_h));
    int new_w = (int)(img_w * scale);
    int new_h = (int)(img_h * scale);
    if (checked && (new_w < 1 || new_h < 1 || ctx->pad_divisor <= 0)) {
        fprintf(stderr, "ocr_detect: invalid resized dimensions; crop or pad extreme-aspect-ratio images\n");
        return {};
    }

    // Keep very short lines visible to the detector and avoid the extreme
    // aspect-ratio failure mode common on receipt/document strips.
    int content_h = new_h;
    if (options.min_height > 0) content_h = std::max(content_h, options.min_height);
    if (options.width_height_ratio > 0.0f) {
        content_h = std::max(content_h, (int)std::ceil(new_w / options.width_height_ratio));
    }
    const int top_pad = (content_h - new_h) / 2;

    // Pad to multiple of pad_divisor
    int pad_w = (ctx->pad_divisor - new_w % ctx->pad_divisor) % ctx->pad_divisor;
    int pad_h = (ctx->pad_divisor - content_h % ctx->pad_divisor) % ctx->pad_divisor;
    int padded_w = new_w + pad_w;
    int padded_h = content_h + pad_h;
    if (checked &&
        (padded_w <= 0 || padded_h <= 0 || size_t(padded_w) > (size_t(16) * 1024 * 1024) / size_t(padded_h))) {
        fprintf(stderr, "ocr_detect: checked detection exceeds its padded image size limit\n");
        return {};
    }

    // Allocate CHW buffer
    std::vector<float> pixels(3 * padded_h * padded_w, 0.0f);

    // Simple bilinear resize + normalize
    for (int c = 0; c < 3; c++) {
        for (int y = 0; y < new_h; y++) {
            float src_y = y / scale;
            int sy0 = (int)src_y;
            int sy1 = std::min(sy0 + 1, img_h - 1);
            float fy = src_y - sy0;

            for (int x = 0; x < new_w; x++) {
                float src_x = x / scale;
                int sx0 = (int)src_x;
                int sx1 = std::min(sx0 + 1, img_w - 1);
                float fx = src_x - sx0;

                const int src_c = img_c == 1 ? 0 : c;
                float v00 = raw[(sy0 * img_w + sx0) * img_c + src_c];
                float v01 = raw[(sy0 * img_w + sx1) * img_c + src_c];
                float v10 = raw[(sy1 * img_w + sx0) * img_c + src_c];
                float v11 = raw[(sy1 * img_w + sx1) * img_c + src_c];
                float val = v00 * (1 - fx) * (1 - fy) + v01 * fx * (1 - fy) + v10 * (1 - fx) * fy + v11 * fx * fy;

                // Normalize: (pixel - mean) / std
                val = (val - ctx->img_mean[c]) / ctx->img_std[c];

                // Store in CHW layout: [c * H * W + y * W + x]
                pixels[c * padded_h * padded_w + (y + top_pad) * padded_w + x] = val;
            }
        }
    }

    if (ctx->bench)
        fprintf(stderr, "ocr_detect: raw %dx%d -> %dx%d (content %dx%d, pad-top %d, padded %dx%d, max-side %d)\n",
                img_w, img_h, new_w, new_h, new_w, content_h, top_pad, padded_w, padded_h, options.max_side);

    // Run detection
    auto boxes = detect_with_options(ctx, pixels.data(), padded_h, padded_w, options.prob_threshold,
                                     options.box_threshold, options.unclip_ratio, options.dilation,
                                     options.max_candidates, options.scoring, checked, options.score_undilated);

    // Scale coordinates back to original image space
    float inv_scale = 1.0f / scale;
    for (auto & b : boxes) {
        b.x *= inv_scale;
        b.y = (b.y - top_pad) * inv_scale;
        b.w *= inv_scale;
        b.h *= inv_scale;
        for (int i = 0; i < 4; i++) {
            b.qx[i] *= inv_scale;
            b.qy[i] = (b.qy[i] - top_pad) * inv_scale;
        }
        b.x = std::max(0.0f, std::min(b.x, (float)img_w));
        b.y = std::max(0.0f, std::min(b.y, (float)img_h));
        b.w = std::max(0.0f, std::min(b.w, (float)img_w - b.x));
        b.h = std::max(0.0f, std::min(b.h, (float)img_h - b.y));
        for (int i = 0; i < 4; i++) {
            b.qx[i] = std::max(0.0f, std::min(b.qx[i], (float)img_w));
            b.qy[i] = std::max(0.0f, std::min(b.qy[i], (float)img_h));
        }
    }

    return boxes;
}

std::vector<text_box> detect_rgb_ex(context * ctx, const uint8_t * raw, int img_w, int img_h, int img_c,
                                    const detect_options & options) {
    return detect_rgb_impl(ctx, raw, img_w, img_h, img_c, options, false);
}

bool detect_rgb_checked(context * ctx, const uint8_t * raw, int img_w, int img_h, int img_c,
                        const detect_options & options, std::vector<text_box> & boxes, std::string & error) {
    boxes.clear();
    error.clear();
    if (!ctx) {
        error = "text detector context is null";
        return false;
    }
    ctx->last_prob_map.clear();
    ctx->last_prob_h = ctx->last_prob_w = 0;
    ctx->last_intermediates.clear();
    if (!raw || img_w <= 0 || img_h <= 0 || (img_c != 1 && img_c != 3) || options.target_short_side <= 0) {
        error = "invalid text detector image or options";
        return false;
    }
    boxes = detect_rgb_impl(ctx, raw, img_w, img_h, img_c, options, true);
    if (ctx->last_prob_map.empty() || ctx->last_prob_h <= 0 || ctx->last_prob_w <= 0) {
        boxes.clear();
        error = "text detection failed; no completed finite probability map";
        return false;
    }
    return true;
}

std::vector<text_box> detect_rgb(context * ctx, const uint8_t * raw, int img_w, int img_h, int img_c,
                                 float prob_threshold, float box_threshold, float unclip_ratio, int target_short_side) {
    detect_options options = rapid_defaults();
    options.prob_threshold = prob_threshold;
    options.box_threshold = box_threshold;
    options.unclip_ratio = unclip_ratio;
    options.target_short_side = target_short_side;
    return detect_rgb_ex(ctx, raw, img_w, img_h, img_c, options);
}

std::vector<text_box> detect_file_ex(context * ctx, const char * path, const detect_options & options) {
    if (!ctx || !path) return {};

    int img_w = 0, img_h = 0, img_c = 0;
    unsigned char * raw = stbi_load(path, &img_w, &img_h, &img_c, 3);
    if (!raw) {
        fprintf(stderr, "ocr_detect: cannot load image: %s\n", path);
        return {};
    }
    auto boxes = detect_rgb_ex(ctx, raw, img_w, img_h, 3, options);
    stbi_image_free(raw);
    return boxes;
}

std::vector<text_box> detect_file(context * ctx, const char * path, float prob_threshold, float box_threshold,
                                  float unclip_ratio, int target_short_side) {
    detect_options options = rapid_defaults();
    options.prob_threshold = prob_threshold;
    options.box_threshold = box_threshold;
    options.unclip_ratio = unclip_ratio;
    options.target_short_side = target_short_side;
    return detect_file_ex(ctx, path, options);
}

const float * get_prob_map(const context * ctx, int * out_h, int * out_w) {
    if (!ctx || ctx->last_prob_map.empty()) return nullptr;
    if (out_h) *out_h = ctx->last_prob_h;
    if (out_w) *out_w = ctx->last_prob_w;
    return ctx->last_prob_map.data();
}

bool get_intermediate(const context * ctx, const char * name, const float ** data, size_t * n_elem) {
    if (!ctx || !name || !data || !n_elem) return false;
    const auto it = ctx->last_intermediates.find(name);
    if (it == ctx->last_intermediates.end()) return false;
    *data = it->second.data();
    *n_elem = it->second.size();
    return true;
}

void free(context * ctx) {
    if (!ctx) return;
    if (ctx->graph_ctx) ggml_free(ctx->graph_ctx);
    if (ctx->galloc) ggml_gallocr_free(ctx->galloc);
    if (ctx->backend) crispasr_free_gpu_backend(ctx->backend);
    core_gguf::free_weights(ctx->wl);
    delete ctx;
}

} // namespace ocr_detect
