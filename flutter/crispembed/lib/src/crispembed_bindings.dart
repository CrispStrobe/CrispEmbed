/// Raw FFI bindings to libcrispembed.
///
/// These mirror the C API in src/crispembed.h exactly.
/// Prefer using the high-level [CrispEmbed] class instead.
library;

import 'dart:ffi';

import 'package:ffi/ffi.dart';

// Opaque handle
typedef CrispembedContext = Void;

// OXR recognition/read-order context; enable CRISPEMBED_OXR.
typedef OxrInitNative = Pointer<Void> Function(Pointer<Utf8>, Int32);
typedef OxrInit = Pointer<Void> Function(Pointer<Utf8>, int);
typedef OxrFreeNative = Void Function(Pointer<Void>);
typedef OxrFree = void Function(Pointer<Void>);
typedef OxrPredictNative = Pointer<Utf8> Function(Pointer<Void>, Pointer<Uint8>, Int32, Int32, Int32, Pointer<Utf8>, Int32, Float);
typedef OxrPredict = Pointer<Utf8> Function(Pointer<Void>, Pointer<Uint8>, int, int, int, Pointer<Utf8>, int, double);
typedef OxrStringNative = Pointer<Utf8> Function(Pointer<Void>);
typedef OxrString = Pointer<Utf8> Function(Pointer<Void>);
typedef OxrLayoutDetectNative = Pointer<Utf8> Function(Pointer<Void>, Pointer<Uint8>, Int32, Int32, Int32, Float);
typedef OxrLayoutDetect = Pointer<Utf8> Function(Pointer<Void>, Pointer<Uint8>, int, int, int, double);
typedef OxrProcessPagesNative = Pointer<Utf8> Function(Pointer<Void>, Pointer<Pointer<Uint8>>, Pointer<Int32>,
    Pointer<Int32>, Pointer<Int32>, Int32, Pointer<Void>, Pointer<Int32>, Pointer<Utf8>, Pointer<Utf8>);
typedef OxrProcessPages = Pointer<Utf8> Function(Pointer<Void>, Pointer<Pointer<Uint8>>, Pointer<Int32>,
    Pointer<Int32>, Pointer<Int32>, int, Pointer<Void>, Pointer<Int32>, Pointer<Utf8>, Pointer<Utf8>);
typedef OxrAttachLayoutNative = Int32 Function(Pointer<Void>, Pointer<Utf8>, Int32);
typedef OxrAttachLayout = int Function(Pointer<Void>, Pointer<Utf8>, int);
typedef OxrRenderNative = Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>);
typedef OxrRender = Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>);

// Experimental MinerU2.5-Pro resident context; enable CRISPEMBED_MINERU25_PRO.
typedef MineruInitNative = Pointer<Void> Function(Pointer<Utf8>, Int32);
typedef MineruInit = Pointer<Void> Function(Pointer<Utf8>, int);
typedef MineruFreeNative = Void Function(Pointer<Void>);
typedef MineruFree = void Function(Pointer<Void>);
typedef MineruPredictNative = Pointer<Utf8> Function(Pointer<Void>, Pointer<Uint8>, Int32, Int32, Int32, Pointer<Utf8>, Int32);
typedef MineruPredict = Pointer<Utf8> Function(Pointer<Void>, Pointer<Uint8>, int, int, int, Pointer<Utf8>, int);
typedef MineruExtractNative = Pointer<Utf8> Function(Pointer<Void>, Pointer<Uint8>, Int32, Int32, Int32, Int32, Int32);
typedef MineruExtract = Pointer<Utf8> Function(Pointer<Void>, Pointer<Uint8>, int, int, int, int, int);
typedef MineruDocumentNative = Pointer<Utf8> Function(Pointer<Void>, Pointer<Uint8>, Int32, Int32, Int32, Pointer<Utf8>, Int32);
typedef MineruDocument = Pointer<Utf8> Function(Pointer<Void>, Pointer<Uint8>, int, int, int, Pointer<Utf8>, int);
typedef MineruRenderNative = Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>);
typedef MineruRender = Pointer<Utf8> Function(Pointer<Void>, Pointer<Utf8>);
typedef MineruStringNative = Pointer<Utf8> Function(Pointer<Void>);
typedef MineruString = Pointer<Utf8> Function(Pointer<Void>);

// --- Lifecycle ---
typedef CrispembedInitNative = Pointer<CrispembedContext> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedInit = Pointer<CrispembedContext> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedFreeNative = Void Function(Pointer<CrispembedContext> ctx);
typedef CrispembedFree = void Function(Pointer<CrispembedContext> ctx);

// --- Configuration ---
typedef CrispembedSetDimNative = Void Function(
    Pointer<CrispembedContext> ctx, Int32 dim);
typedef CrispembedSetDim = void Function(
    Pointer<CrispembedContext> ctx, int dim);

typedef CrispembedSetPrefixNative = Void Function(
    Pointer<CrispembedContext> ctx, Pointer<Utf8> prefix);
typedef CrispembedSetPrefix = void Function(
    Pointer<CrispembedContext> ctx, Pointer<Utf8> prefix);

typedef CrispembedGetPrefixNative = Pointer<Utf8> Function(
    Pointer<CrispembedContext> ctx);
typedef CrispembedGetPrefix = Pointer<Utf8> Function(
    Pointer<CrispembedContext> ctx);

typedef CrispembedCacheDirNative = Pointer<Utf8> Function();
typedef CrispembedCacheDir = Pointer<Utf8> Function();

typedef CrispembedResolveModelNative = Pointer<Utf8> Function(
    Pointer<Utf8> arg, Int32 autoDownload);
typedef CrispembedResolveModel = Pointer<Utf8> Function(
    Pointer<Utf8> arg, int autoDownload);

typedef CrispembedResolveModelAcceptingNative = Pointer<Utf8> Function(
    Pointer<Utf8> arg, Int32 autoDownload, Pointer<Utf8> acceptedSpdx);
typedef CrispembedResolveModelAccepting = Pointer<Utf8> Function(
    Pointer<Utf8> arg, int autoDownload, Pointer<Utf8> acceptedSpdx);

typedef CrispembedModelLicenseInfoNative = Int32 Function(
    Pointer<Utf8> name,
    Pointer<Pointer<Utf8>> outName,
    Pointer<Pointer<Utf8>> outSpdx,
    Pointer<Pointer<Utf8>> outCardUrl,
    Pointer<Pointer<Utf8>> outDisplayName);
typedef CrispembedModelLicenseInfo = int Function(
    Pointer<Utf8> name,
    Pointer<Pointer<Utf8>> outName,
    Pointer<Pointer<Utf8>> outSpdx,
    Pointer<Pointer<Utf8>> outCardUrl,
    Pointer<Pointer<Utf8>> outDisplayName);

typedef CrispembedPrefixNative = Pointer<Utf8> Function(
    Pointer<Utf8> modelName);
typedef CrispembedPrefix = Pointer<Utf8> Function(Pointer<Utf8> modelName);

typedef CrispembedNModelsNative = Int32 Function();
typedef CrispembedNModels = int Function();

typedef CrispembedModelStringNative = Pointer<Utf8> Function(Int32 index);
typedef CrispembedModelString = Pointer<Utf8> Function(int index);

// --- Dense encoding ---
typedef CrispembedEncodeNative = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx, Pointer<Utf8> text, Pointer<Int32> outNDim);
typedef CrispembedEncode = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx, Pointer<Utf8> text, Pointer<Int32> outNDim);

typedef CrispembedEncodeBatchNative = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Pointer<Utf8>> texts,
    Int32 nTexts,
    Pointer<Int32> outNDim);
typedef CrispembedEncodeBatch = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Pointer<Utf8>> texts,
    int nTexts,
    Pointer<Int32> outNDim);

// --- Capability queries ---
typedef CrispembedHasSparseNative = Int32 Function(
    Pointer<CrispembedContext> ctx);
typedef CrispembedHasSparse = int Function(Pointer<CrispembedContext> ctx);

typedef CrispembedHasColbertNative = Int32 Function(
    Pointer<CrispembedContext> ctx);
typedef CrispembedHasColbert = int Function(Pointer<CrispembedContext> ctx);

typedef CrispembedEncodeTokensNative = Pointer<Float> Function(
    Pointer<CrispembedContext>, Pointer<Utf8>, Pointer<Int32>, Pointer<Int32>);
typedef CrispembedEncodeTokens = Pointer<Float> Function(
    Pointer<CrispembedContext>, Pointer<Utf8>, Pointer<Int32>, Pointer<Int32>);
typedef CrispembedTokenIdsNative = Pointer<Int32> Function(Pointer<CrispembedContext>);
typedef CrispembedTokenIds = Pointer<Int32> Function(Pointer<CrispembedContext>);
typedef CrispembedMaskedLogitsNative = Pointer<Float> Function(
    Pointer<CrispembedContext>, Pointer<Utf8>, Pointer<Int32>, Pointer<Int32>, Pointer<Pointer<Int32>>);
typedef CrispembedMaskedLogits = Pointer<Float> Function(
    Pointer<CrispembedContext>, Pointer<Utf8>, Pointer<Int32>, Pointer<Int32>, Pointer<Pointer<Int32>>);
typedef CrispembedTokenBytesNative = Pointer<Uint8> Function(Pointer<CrispembedContext>, Int32, Pointer<Int32>);
typedef CrispembedTokenBytes = Pointer<Uint8> Function(Pointer<CrispembedContext>, int, Pointer<Int32>);

typedef CrispembedIsRerankerNative = Int32 Function(
    Pointer<CrispembedContext> ctx);
typedef CrispembedIsReranker = int Function(Pointer<CrispembedContext> ctx);

// --- Sparse encoding ---
typedef CrispembedEncodeSparseNative = Int32 Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Utf8> text,
    Pointer<Pointer<Int32>> outIndices,
    Pointer<Pointer<Float>> outValues);
typedef CrispembedEncodeSparse = int Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Utf8> text,
    Pointer<Pointer<Int32>> outIndices,
    Pointer<Pointer<Float>> outValues);

// --- ColBERT multi-vector encoding ---
typedef CrispembedEncodeMultivecNative = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Utf8> text,
    Pointer<Int32> outNTokens,
    Pointer<Int32> outDim);
typedef CrispembedEncodeMultivec = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Utf8> text,
    Pointer<Int32> outNTokens,
    Pointer<Int32> outDim);

// --- ColBERT MaxSim scoring ---
typedef CrispembedColbertScoreNative = Float Function(Pointer<Float> queryVecs,
    Int32 nQuery, Pointer<Float> docVecs, Int32 nDoc, Int32 dim);
typedef CrispembedColbertScore = double Function(Pointer<Float> queryVecs,
    int nQuery, Pointer<Float> docVecs, int nDoc, int dim);

// --- Reranker ---
typedef CrispembedRerankNative = Float Function(Pointer<CrispembedContext> ctx,
    Pointer<Utf8> query, Pointer<Utf8> document);
typedef CrispembedRerank = double Function(Pointer<CrispembedContext> ctx,
    Pointer<Utf8> query, Pointer<Utf8> document);

// --- Audio encoding (BidirLM-Omni and similar) ---
typedef CrispembedHasAudioNative = Int32 Function(
    Pointer<CrispembedContext> ctx);
typedef CrispembedHasAudio = int Function(Pointer<CrispembedContext> ctx);

typedef CrispembedEncodeAudioNative = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Float> pcmSamples,
    Int32 nSamples,
    Pointer<Int32> outDim);
typedef CrispembedEncodeAudio = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Float> pcmSamples,
    int nSamples,
    Pointer<Int32> outDim);

// --- Image encoding (BidirLM-Omni vision tower) ---
typedef CrispembedHasVisionNative = Int32 Function(
    Pointer<CrispembedContext> ctx);
typedef CrispembedHasVision = int Function(Pointer<CrispembedContext> ctx);

typedef CrispembedEncodeImageNative = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Float> pixelPatches,
    Int32 nPatches,
    Pointer<Int32> gridThw,
    Int32 nImages,
    Pointer<Int32> outDim);
typedef CrispembedEncodeImage = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Float> pixelPatches,
    int nPatches,
    Pointer<Int32> gridThw,
    int nImages,
    Pointer<Int32> outDim);

typedef CrispembedEncodeImageRawNative = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Float> pixelPatches,
    Int32 nPatches,
    Pointer<Int32> gridThw,
    Int32 nImages,
    Pointer<Int32> outNMerged,
    Pointer<Int32> outDim,
    Pointer<Int32> outNDeepstack);
typedef CrispembedEncodeImageRaw = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Float> pixelPatches,
    int nPatches,
    Pointer<Int32> gridThw,
    int nImages,
    Pointer<Int32> outNMerged,
    Pointer<Int32> outDim,
    Pointer<Int32> outNDeepstack);

// --- Ctx prefix (GGUF metadata) ---
typedef CrispembedCtxQueryPrefixNative = Pointer<Utf8> Function(Pointer<Void>);
typedef CrispembedCtxQueryPrefixDart = Pointer<Utf8> Function(Pointer<Void>);

typedef CrispembedCtxPassagePrefixNative = Pointer<Utf8> Function(
    Pointer<Void>);
typedef CrispembedCtxPassagePrefixDart = Pointer<Utf8> Function(Pointer<Void>);

// --- Face detection & recognition ---
typedef CrispembedAcceptBiometricUseNative = Void Function();
typedef CrispembedAcceptBiometricUseDart = void Function();

typedef CrispembedFaceInitNative = Pointer<Void> Function(Pointer<Utf8>, Int32);
typedef CrispembedFaceInitDart = Pointer<Void> Function(Pointer<Utf8>, int);

typedef CrispembedFaceDimNative = Int32 Function(Pointer<Void>);
typedef CrispembedFaceDimDart = int Function(Pointer<Void>);

typedef CrispembedFaceTypeNative = Pointer<Utf8> Function(Pointer<Void>);
typedef CrispembedFaceTypeDart = Pointer<Utf8> Function(Pointer<Void>);

typedef CrispembedDetectFacesNative = Pointer<Void> Function(
    Pointer<Void>, Pointer<Utf8>, Float, Int32, Pointer<Int32>);
typedef CrispembedDetectFacesDart = Pointer<Void> Function(
    Pointer<Void>, Pointer<Utf8>, double, int, Pointer<Int32>);

typedef CrispembedEncodeFaceNative = Pointer<Float> Function(
    Pointer<Void>, Pointer<Utf8>, Pointer<Float>, Pointer<Int32>);
typedef CrispembedEncodeFaceDart = Pointer<Float> Function(
    Pointer<Void>, Pointer<Utf8>, Pointer<Float>, Pointer<Int32>);

typedef CrispembedFacePipelineNative = Pointer<Void> Function(
    Pointer<Void>, Pointer<Void>, Pointer<Utf8>, Float, Int32, Pointer<Int32>);
typedef CrispembedFacePipelineDart = Pointer<Void> Function(
    Pointer<Void>, Pointer<Void>, Pointer<Utf8>, double, int, Pointer<Int32>);

typedef CrispembedFaceFreeNative = Void Function(Pointer<Void>);
typedef CrispembedFaceFreeDart = void Function(Pointer<Void>);

// --- Vision file-based encoding ---
typedef CrispembedEncodeImageFileNative = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Utf8> imagePath,
    Pointer<Int32> outDim);
typedef CrispembedEncodeImageFileDart = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Utf8> imagePath,
    Pointer<Int32> outDim);

typedef CrispembedEncodeTextWithImageFileNative = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Utf8> text,
    Pointer<Utf8> imagePath,
    Pointer<Int32> outDim);
typedef CrispembedEncodeTextWithImageFileDart = Pointer<Float> Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Utf8> text,
    Pointer<Utf8> imagePath,
    Pointer<Int32> outDim);

// --- Math OCR (unified — auto-detects architecture) ---
typedef CrispembedMathOcrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedMathOcrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedMathOcrRecognizeNative = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixelBytes,
    Int32 width,
    Int32 height,
    Int32 channels,
    Pointer<Int32> outLen);
typedef CrispembedMathOcrRecognizeDart = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixelBytes,
    int width,
    int height,
    int channels,
    Pointer<Int32> outLen);

typedef CrispembedMathOcrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedMathOcrFreeDart = void Function(Pointer<Void> ctx);

// --- Standalone ViT image embedding (SigLIP, CLIP) ---
typedef CrispembedVitInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedVitInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedVitDimNative = Int32 Function(Pointer<Void> ctx);
typedef CrispembedVitDimDart = int Function(Pointer<Void> ctx);

typedef CrispembedVitEncodeFileNative = Pointer<Float> Function(
    Pointer<Void> ctx, Pointer<Utf8> imagePath, Pointer<Int32> outDim);
typedef CrispembedVitEncodeFileDart = Pointer<Float> Function(
    Pointer<Void> ctx, Pointer<Utf8> imagePath, Pointer<Int32> outDim);

typedef CrispembedVitFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedVitFreeDart = void Function(Pointer<Void> ctx);

// --- General OCR Pipeline (text detection + recognition) ---
typedef CrispembedOcrInitNative = Pointer<Void> Function(
    Pointer<Utf8> detModelPath, Pointer<Utf8> recModelPath, Int32 nThreads);
typedef CrispembedOcrInitDart = Pointer<Void> Function(
    Pointer<Utf8> detModelPath, Pointer<Utf8> recModelPath, int nThreads);

typedef CrispembedOcrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedOcrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedOcrRunNative = Pointer<Void> Function(
    Pointer<Void> ctx, Pointer<Utf8> imagePath, Pointer<Int32> outN);
typedef CrispembedOcrRunDart = Pointer<Void> Function(
    Pointer<Void> ctx, Pointer<Utf8> imagePath, Pointer<Int32> outN);

typedef CrispembedOcrRecognizeNative = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Utf8> imagePath, Pointer<Int32> outLen);
typedef CrispembedOcrRecognizeDart = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Utf8> imagePath, Pointer<Int32> outLen);

// --- Named Entity Recognition (GLiNER) ---
typedef CrispembedNerInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedNerInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedNerFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedNerFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedNerExtractNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Utf8> text,
    Pointer<Pointer<Utf8>> labels,
    Int32 nLabels,
    Float threshold,
    Pointer<Pointer<Void>> outEntities);
typedef CrispembedNerExtractDart = int Function(
    Pointer<Void> ctx,
    Pointer<Utf8> text,
    Pointer<Pointer<Utf8>> labels,
    int nLabels,
    double threshold,
    Pointer<Pointer<Void>> outEntities);

// --- LiLT — Language-independent Layout Transformer ---
typedef CrispembedLiltInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedLiltInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedLiltFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedLiltFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedLiltClassifyNative = Pointer<Void> Function(
    Pointer<Void> ctx,
    Pointer<Int32> inputIds,
    Pointer<Int32> bbox,
    Int32 nTokens,
    Pointer<Int32> outN);
typedef CrispembedLiltClassifyDart = Pointer<Void> Function(
    Pointer<Void> ctx,
    Pointer<Int32> inputIds,
    Pointer<Int32> bbox,
    int nTokens,
    Pointer<Int32> outN);

typedef CrispembedLiltNumLabelsNative = Int32 Function(Pointer<Void> ctx);
typedef CrispembedLiltNumLabelsDart = int Function(Pointer<Void> ctx);

// --- Text LID — Language Identification ---
typedef TextLidInitNative = Pointer<Void> Function(
    Pointer<Utf8> ggufPath, Int32 nThreads);
typedef TextLidInitDart = Pointer<Void> Function(
    Pointer<Utf8> ggufPath, int nThreads);

typedef TextLidFreeNative = Void Function(Pointer<Void> ctx);
typedef TextLidFreeDart = void Function(Pointer<Void> ctx);

typedef TextLidPredictNative = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Utf8> text, Pointer<Float> outConf);
typedef TextLidPredictDart = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Utf8> text, Pointer<Float> outConf);

typedef TextLidNLabelsNative = Int32 Function(Pointer<Void> ctx);
typedef TextLidNLabelsDart = int Function(Pointer<Void> ctx);

// --- Truecaser — BiLSTM character-level ---
typedef TruecaserLstmInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath);
typedef TruecaserLstmInitDart = Pointer<Void> Function(Pointer<Utf8> modelPath);

typedef TruecaserLstmFreeNative = Void Function(Pointer<Void> ctx);
typedef TruecaserLstmFreeDart = void Function(Pointer<Void> ctx);

typedef TruecaserLstmProcessNative = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Utf8> text);
typedef TruecaserLstmProcessDart = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Utf8> text);

// --- Key Information Extraction (KIE) — OCR + NER pipeline ---
typedef CrispembedKieInitNative = Pointer<Void> Function(
    Pointer<Utf8> ocrDetModel,
    Pointer<Utf8> ocrRecModel,
    Pointer<Utf8> nerModel,
    Int32 nThreads);
typedef CrispembedKieInitDart = Pointer<Void> Function(
    Pointer<Utf8> ocrDetModel,
    Pointer<Utf8> ocrRecModel,
    Pointer<Utf8> nerModel,
    int nThreads);

typedef CrispembedKieFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedKieFreeDart = void Function(Pointer<Void> ctx);

// crispembed_kie_extract returns crispembed_kie_result by value.
// Layout: Pointer fields, int n_fields, char* ocr_text, float ocr_confidence, int n_ocr_regions
typedef CrispembedKieExtractNative = CrispembedKieResultFFI Function(
    Pointer<Void> ctx,
    Pointer<Utf8> imagePath,
    Pointer<Pointer<Utf8>> labels,
    Int32 nLabels,
    Float threshold);
typedef CrispembedKieExtractDart = CrispembedKieResultFFI Function(
    Pointer<Void> ctx,
    Pointer<Utf8> imagePath,
    Pointer<Pointer<Utf8>> labels,
    int nLabels,
    double threshold);

/// FFI struct matching crispembed_kie_result (returned by value).
final class CrispembedKieResultFFI extends Struct {
  external Pointer<Void> fields;

  @Int32()
  external int nFields;

  external Pointer<Utf8> ocrText;

  @Float()
  external double ocrConfidence;

  @Int32()
  external int nOcrRegions;
}

// --- OCR Orchestrator (source-type routing + cleanup + accept-gate) ---
// Uses the simple init path: crispembed_ocr_pipeline_init(params*, n_threads)
// The params struct is built in Dart and passed as a pointer.
typedef CrispembedOcrPipelineInitNative = Pointer<Void> Function(
    Pointer<Void> params, Int32 nThreads);
typedef CrispembedOcrPipelineInitDart = Pointer<Void> Function(
    Pointer<Void> params, int nThreads);

typedef CrispembedOcrPipelineRunNative = Pointer<Void> Function(
    Pointer<Void> ctx,
    Pointer<Utf8> imagePath,
    Pointer<Int32> outN,
    Pointer<Pointer<Utf8>> outText,
    Pointer<Float> outConf);
typedef CrispembedOcrPipelineRunDart = Pointer<Void> Function(
    Pointer<Void> ctx,
    Pointer<Utf8> imagePath,
    Pointer<Int32> outN,
    Pointer<Pointer<Utf8>> outText,
    Pointer<Float> outConf);

typedef CrispembedOcrPipelineFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedOcrPipelineFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedOcrPipelineReviewNative = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Int32> outLength);
typedef CrispembedOcrPipelineReviewDart = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Int32> outLength);

typedef CrispembedOcrPipelineDefaultsNative = Void Function(
    Pointer<Void> outParams);
typedef CrispembedOcrPipelineDefaultsDart = void Function(
    Pointer<Void> outParams);

// --- PDF DPI Profiling ---
typedef CrispembedPdfPageDpiNative = Int32 Function(Pointer<Utf8> pdfPath,
    Int32 page, Pointer<Float> outDpi, Pointer<Int32> outNImages);
typedef CrispembedPdfPageDpiDart = int Function(Pointer<Utf8> pdfPath, int page,
    Pointer<Float> outDpi, Pointer<Int32> outNImages);

// --- Classical Preprocessing ---
typedef CrispembedDewarpNative = Int32 Function(Pointer<Uint8> gray, Int32 w,
    Int32 h, Pointer<Uint8> out, Pointer<Int32> outW, Pointer<Int32> outH);
typedef CrispembedDewarpDart = int Function(Pointer<Uint8> gray, int w, int h,
    Pointer<Uint8> out, Pointer<Int32> outW, Pointer<Int32> outH);

typedef CrispembedTpsAutoDewarpNative = Int32 Function(Pointer<Uint8> gray,
    Int32 w, Int32 h, Pointer<Utf8> modelPath, Pointer<Uint8> out);
typedef CrispembedTpsAutoDewarpDart = int Function(Pointer<Uint8> gray, int w,
    int h, Pointer<Utf8> modelPath, Pointer<Uint8> out);

final class CrispembedHeocrTableBoxFFI extends Struct {
  @Float()
  external double score;
  @Float()
  external double x0;
  @Float()
  external double y0;
  @Float()
  external double x1;
  @Float()
  external double y1;
}

typedef CrispembedUvdocInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedUvdocInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);
typedef CrispembedUvdocFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedUvdocFreeDart = void Function(Pointer<Void> ctx);
typedef CrispembedUvdocFreeImageNative = Void Function(Pointer<Void> pixels);
typedef CrispembedUvdocFreeImageDart = void Function(Pointer<Void> pixels);
typedef CrispembedUvdocGridNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 w,
    Int32 h,
    Int32 channels,
    Pointer<Float> outXy,
    Int32 capacity,
    Pointer<Int32> outRows,
    Pointer<Int32> outCols);
typedef CrispembedUvdocGridDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int w,
    int h,
    int channels,
    Pointer<Float> outXy,
    int capacity,
    Pointer<Int32> outRows,
    Pointer<Int32> outCols);
typedef CrispembedUvdocFlattenNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 w,
    Int32 h,
    Int32 channels,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outW,
    Pointer<Int32> outH,
    Pointer<Int32> outCh,
    Pointer<Float> outBend);
typedef CrispembedUvdocFlattenDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int w,
    int h,
    int channels,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outW,
    Pointer<Int32> outH,
    Pointer<Int32> outCh,
    Pointer<Float> outBend);
typedef CrispembedHeocrTableDetInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedHeocrTableDetInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);
typedef CrispembedHeocrTableDetFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedHeocrTableDetFreeDart = void Function(Pointer<Void> ctx);
typedef CrispembedHeocrTableDetDetectNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 w,
    Int32 h,
    Int32 channels,
    Pointer<CrispembedHeocrTableBoxFFI> outBoxes,
    Int32 capacity);
typedef CrispembedHeocrTableDetDetectDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int w,
    int h,
    int channels,
    Pointer<CrispembedHeocrTableBoxFFI> outBoxes,
    int capacity);
typedef CrispembedHeocrTableDetContinuationNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Float> pairFeatures,
    Int32 pairs,
    Pointer<Float> outLogits);
typedef CrispembedHeocrTableDetContinuationDart = int Function(
    Pointer<Void> ctx,
    Pointer<Float> pairFeatures,
    int pairs,
    Pointer<Float> outLogits);

typedef CrispembedFindSkewNative = Int32 Function(Pointer<Uint8> gray, Int32 w,
    Int32 h, Pointer<Float> angle, Pointer<Float> confidence);
typedef CrispembedFindSkewDart = int Function(Pointer<Uint8> gray, int w, int h,
    Pointer<Float> angle, Pointer<Float> confidence);

typedef CrispembedAdaptiveBinarizeNative = Void Function(
    Pointer<Uint8> gray, Int32 w, Int32 h, Pointer<Uint8> out);
typedef CrispembedAdaptiveBinarizeDart = void Function(
    Pointer<Uint8> gray, int w, int h, Pointer<Uint8> out);

typedef CrispembedBackgroundNormNative = Void Function(
    Pointer<Uint8> gray, Int32 w, Int32 h, Pointer<Uint8> out);
typedef CrispembedBackgroundNormDart = void Function(
    Pointer<Uint8> gray, int w, int h, Pointer<Uint8> out);

typedef CrispembedDespeckleNative = Void Function(Pointer<Uint8> gray, Int32 w,
    Int32 h, Int32 maxW, Int32 maxH, Pointer<Uint8> out);
typedef CrispembedDespeckleDart = void Function(
    Pointer<Uint8> gray, int w, int h, int maxW, int maxH, Pointer<Uint8> out);

typedef CrispembedCcDetectNative = Pointer<Void> Function(
    Pointer<Uint8> gray, Int32 w, Int32 h, Pointer<Int32> outN);
typedef CrispembedCcDetectDart = Pointer<Void> Function(
    Pointer<Uint8> gray, int w, int h, Pointer<Int32> outN);

typedef CrispembedCcDetectFreeNative = Void Function(Pointer<Void> results);
typedef CrispembedCcDetectFreeDart = void Function(Pointer<Void> results);

// --- OCR Rendering ---
typedef CrispembedOcrRenderNative = Pointer<Utf8> Function(
    Pointer<Void> results,
    Int32 nResults,
    Int32 pageWidth,
    Int32 pageHeight,
    Pointer<Utf8> format);
typedef CrispembedOcrRenderDart = Pointer<Utf8> Function(Pointer<Void> results,
    int nResults, int pageWidth, int pageHeight, Pointer<Utf8> format);

typedef CrispembedOcrRenderFreeNative = Void Function(Pointer<Utf8> output);
typedef CrispembedOcrRenderFreeDart = void Function(Pointer<Utf8> output);

// --- Punctuation Restoration ---
typedef CrispembedPunctInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedPunctInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedPunctFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedPunctFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedPunctProcessNative = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Utf8> text);
typedef CrispembedPunctProcessDart = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Utf8> text);

// --- Text Super-Resolution (text_sr) ---
typedef CrispembedTextSrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedTextSrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedTextSrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedTextSrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedTextSrUpscaleFactorNative = Int32 Function(Pointer<Void> ctx);
typedef CrispembedTextSrUpscaleFactorDart = int Function(Pointer<Void> ctx);

typedef CrispembedTextSrProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 tileSize,
    Int32 tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);
typedef CrispembedTextSrProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int tileSize,
    int tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);

typedef CrispembedTextSrFreeImageNative = Void Function(Pointer<Uint8> pixels);
typedef CrispembedTextSrFreeImageDart = void Function(Pointer<Uint8> pixels);

// --- TBSRN text-line Super-Resolution (tbsrn_sr) ---
typedef CrispembedTbsrnSrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedTbsrnSrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedTbsrnSrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedTbsrnSrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedTbsrnSrProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);
typedef CrispembedTbsrnSrProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);

typedef CrispembedTbsrnSrFreeImageNative = Void Function(Pointer<Uint8> pixels);
typedef CrispembedTbsrnSrFreeImageDart = void Function(Pointer<Uint8> pixels);

// --- PAN Super-Resolution (pan_sr) ---
typedef CrispembedPanSrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedPanSrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedPanSrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedPanSrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedPanSrScaleNative = Int32 Function(Pointer<Void> ctx);
typedef CrispembedPanSrScaleDart = int Function(Pointer<Void> ctx);

typedef CrispembedPanSrProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 tileSize,
    Int32 tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);
typedef CrispembedPanSrProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int tileSize,
    int tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);

typedef CrispembedPanSrFreeImageNative = Void Function(Pointer<Uint8> pixels);
typedef CrispembedPanSrFreeImageDart = void Function(Pointer<Uint8> pixels);

// --- SAM 2.1 image segmentation (sam2) ---
typedef CrispembedSam2InitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedSam2InitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedSam2FreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedSam2FreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedSam2ProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> rgb,
    Int32 width,
    Int32 height,
    Pointer<Float> pointsXy,
    Pointer<Int32> labels,
    Int32 nPoints,
    Pointer<Float> boxXyxy,
    Int32 multimask,
    Pointer<Pointer<Uint8>> outMasks,
    Pointer<Float> outScores,
    Pointer<Int32> outCount);
typedef CrispembedSam2ProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> rgb,
    int width,
    int height,
    Pointer<Float> pointsXy,
    Pointer<Int32> labels,
    int nPoints,
    Pointer<Float> boxXyxy,
    int multimask,
    Pointer<Pointer<Uint8>> outMasks,
    Pointer<Float> outScores,
    Pointer<Int32> outCount);

typedef CrispembedSam2FreeMasksNative = Void Function(Pointer<Uint8> masks);
typedef CrispembedSam2FreeMasksDart = void Function(Pointer<Uint8> masks);

// --- HAT Super-Resolution (hat_sr) ---
typedef CrispembedHatSrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedHatSrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedHatSrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedHatSrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedHatSrScaleNative = Int32 Function(Pointer<Void> ctx);
typedef CrispembedHatSrScaleDart = int Function(Pointer<Void> ctx);

typedef CrispembedHatSrProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 tileSize,
    Int32 tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);
typedef CrispembedHatSrProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int tileSize,
    int tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);

typedef CrispembedHatSrFreeImageNative = Void Function(Pointer<Uint8> pixels);
typedef CrispembedHatSrFreeImageDart = void Function(Pointer<Uint8> pixels);

// --- DAT Super-Resolution (Dual Aggregation Transformer, ICCV 2023) ---
typedef CrispembedDatSrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedDatSrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedDatSrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedDatSrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedDatSrProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 tileW,
    Int32 tileH,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);
typedef CrispembedDatSrProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int tileW,
    int tileH,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);

typedef CrispembedDatSrFreeImageNative = Void Function(Pointer<Uint8> pixels);
typedef CrispembedDatSrFreeImageDart = void Function(Pointer<Uint8> pixels);

// --- Restormer image restoration ---
typedef CrispembedRestormerInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedRestormerInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedRestormerFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedRestormerFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedRestormerProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 tileSize,
    Int32 tileOverlap,
    Pointer<Pointer<Uint8>> outPixels);
typedef CrispembedRestormerProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int tileSize,
    int tileOverlap,
    Pointer<Pointer<Uint8>> outPixels);

typedef CrispembedRestormerFreeImageNative = Void Function(
    Pointer<Uint8> pixels);
typedef CrispembedRestormerFreeImageDart = void Function(Pointer<Uint8> pixels);

// --- SAFMN Super-Resolution (safmn_sr) ---
typedef CrispembedSafmnSrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedSafmnSrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedSafmnSrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedSafmnSrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedSafmnSrScaleNative = Int32 Function(Pointer<Void> ctx);
typedef CrispembedSafmnSrScaleDart = int Function(Pointer<Void> ctx);

typedef CrispembedSafmnSrProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 tileSize,
    Int32 tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);
typedef CrispembedSafmnSrProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int tileSize,
    int tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);

typedef CrispembedSafmnSrFreeImageNative = Void Function(Pointer<Uint8> pixels);
typedef CrispembedSafmnSrFreeImageDart = void Function(Pointer<Uint8> pixels);

// --- Table Structure Recognition (table_parse) ---
typedef CrispembedTableParseInitNative = Pointer<Void> Function(
    Pointer<Utf8> ocrModelPath, Int32 nThreads);
typedef CrispembedTableParseInitDart = Pointer<Void> Function(
    Pointer<Utf8> ocrModelPath, int nThreads);

typedef CrispembedTableParseFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedTableParseFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedTableParseToHtmlNative = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Uint8> gray, Int32 width, Int32 height);
typedef CrispembedTableParseToHtmlDart = Pointer<Utf8> Function(
    Pointer<Void> ctx, Pointer<Uint8> gray, int width, int height);

typedef CrispembedTableParseFreeStringNative = Void Function(Pointer<Utf8> str);
typedef CrispembedTableParseFreeStringDart = void Function(Pointer<Utf8> str);
// --- Real-ESRGAN Super-Resolution (esrgan_sr) ---
typedef CrispembedEsrganSrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedEsrganSrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedEsrganSrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedEsrganSrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedEsrganSrScaleNative = Int32 Function(Pointer<Void> ctx);
typedef CrispembedEsrganSrScaleDart = int Function(Pointer<Void> ctx);

typedef CrispembedEsrganSrProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 tileSize,
    Int32 tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);
typedef CrispembedEsrganSrProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int tileSize,
    int tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);

typedef CrispembedEsrganSrFreeImageNative = Void Function(
    Pointer<Uint8> pixels);
typedef CrispembedEsrganSrFreeImageDart = void Function(Pointer<Uint8> pixels);

// --- SwinIR-light Super-Resolution (swinir_sr) ---
typedef CrispembedSwinirSrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedSwinirSrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedSwinirSrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedSwinirSrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedSwinirSrScaleNative = Int32 Function(Pointer<Void> ctx);
typedef CrispembedSwinirSrScaleDart = int Function(Pointer<Void> ctx);

typedef CrispembedSwinirSrProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 tileSize,
    Int32 tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);
typedef CrispembedSwinirSrProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int tileSize,
    int tileOverlap,
    Pointer<Pointer<Uint8>> outPixels,
    Pointer<Int32> outWidth,
    Pointer<Int32> outHeight);

typedef CrispembedSwinirSrFreeImageNative = Void Function(
    Pointer<Uint8> pixels);
typedef CrispembedSwinirSrFreeImageDart = void Function(Pointer<Uint8> pixels);

// --- SCUNet Denoising (scunet) ---
typedef CrispembedScunetInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedScunetInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedScunetFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedScunetFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedScunetProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Pointer<Pointer<Uint8>> outPixels);
typedef CrispembedScunetProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    Pointer<Pointer<Uint8>> outPixels);

typedef CrispembedScunetFreeImageNative = Void Function(Pointer<Uint8> pixels);
typedef CrispembedScunetFreeImageDart = void Function(Pointer<Uint8> pixels);

// --- InstructIR All-in-One Restoration (instructir) ---
typedef CrispembedInstructirInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedInstructirInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedInstructirFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedInstructirFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedInstructirNTasksNative = Int32 Function(Pointer<Void> ctx);
typedef CrispembedInstructirNTasksDart = int Function(Pointer<Void> ctx);

typedef CrispembedInstructirProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Int32 task,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Pointer<Pointer<Uint8>> outPixels);
typedef CrispembedInstructirProcessDart = int Function(
    Pointer<Void> ctx,
    int task,
    Pointer<Uint8> pixels,
    int width,
    int height,
    Pointer<Pointer<Uint8>> outPixels);

typedef CrispembedInstructirFreeImageNative = Void Function(
    Pointer<Uint8> pixels);
typedef CrispembedInstructirFreeImageDart = void Function(
    Pointer<Uint8> pixels);

// --- AdaIR All-in-One Restoration (adair) ---
typedef CrispembedAdairInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedAdairInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedAdairFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedAdairFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedAdairProcessNative = Int32 Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Pointer<Pointer<Uint8>> outPixels);
typedef CrispembedAdairProcessDart = int Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    Pointer<Pointer<Uint8>> outPixels);

typedef CrispembedAdairFreeImageNative = Void Function(Pointer<Uint8> pixels);
typedef CrispembedAdairFreeImageDart = void Function(Pointer<Uint8> pixels);

// --- Layout Detection (RT-DETR docling-heron) ---
typedef CrispembedLayoutInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedLayoutInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedLayoutFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedLayoutFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedLayoutDetectNative = Pointer<Void> Function(Pointer<Void> ctx,
    Pointer<Utf8> imagePath, Float scoreThreshold, Pointer<Int32> outN);
typedef CrispembedLayoutDetectDart = Pointer<Void> Function(Pointer<Void> ctx,
    Pointer<Utf8> imagePath, double scoreThreshold, Pointer<Int32> outN);

// --- HMER Handwritten Math OCR ---
typedef CrispembedHmerOcrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedHmerOcrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedHmerOcrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedHmerOcrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedHmerOcrRecognizeNative = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 channels);
typedef CrispembedHmerOcrRecognizeDart = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int channels);

// --- BTTR Handwritten Math OCR ---
typedef CrispembedBttrOcrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedBttrOcrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedBttrOcrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedBttrOcrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedBttrOcrRecognizeNative = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 channels);
typedef CrispembedBttrOcrRecognizeDart = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int channels);

// --- Text Detection (DBNet/Surya) ---
typedef CrispembedTextDetInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedTextDetInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedTextDetFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedTextDetFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedTextDetNative = Pointer<Void> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 channels,
    Float textThreshold,
    Float lowThreshold,
    Pointer<Int32> outN);
typedef CrispembedTextDetDart = Pointer<Void> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int channels,
    double textThreshold,
    double lowThreshold,
    Pointer<Int32> outN);

// --- Pix2Struct (document understanding) ---
typedef CrispembedPix2StructInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedPix2StructInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedPix2StructFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedPix2StructFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedPix2StructGenerateNative = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> image,
    Int32 width,
    Int32 height,
    Int32 maxTokens);
typedef CrispembedPix2StructGenerateDart = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> image,
    int width,
    int height,
    int maxTokens);

typedef CrispembedPix2StructFreeTextNative = Void Function(Pointer<Utf8> text);
typedef CrispembedPix2StructFreeTextDart = void Function(Pointer<Utf8> text);

typedef CrispembedPix2StructEncodePatchesNative = Pointer<Float> Function(
    Pointer<Void> ctx,
    Pointer<Float> patches,
    Int32 nPatches,
    Pointer<Int32> outDim);
typedef CrispembedPix2StructEncodePatchesDart = Pointer<Float> Function(
    Pointer<Void> ctx,
    Pointer<Float> patches,
    int nPatches,
    Pointer<Int32> outDim);

typedef CrispembedPix2StructConfidencesNative = Pointer<Float> Function(
    Pointer<Void> ctx, Pointer<Int32> nTokens);
typedef CrispembedPix2StructConfidencesDart = Pointer<Float> Function(
    Pointer<Void> ctx, Pointer<Int32> nTokens);

typedef CrispembedPix2StructMeanConfidenceNative = Float Function(
    Pointer<Void> ctx);
typedef CrispembedPix2StructMeanConfidenceDart = double Function(
    Pointer<Void> ctx);

// --- Granite Vision OCR ---
typedef CrispembedGraniteVisionInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedGraniteVisionInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedGraniteVisionFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedGraniteVisionFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedGraniteVisionRecognizeNative = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 channels,
    Pointer<Utf8> prompt,
    Pointer<Int32> outLen);
typedef CrispembedGraniteVisionRecognizeDart = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int channels,
    Pointer<Utf8> prompt,
    Pointer<Int32> outLen);

// --- LightOnOCR ---
typedef CrispembedLightOnOcrInitNative = Pointer<Void> Function(
    Pointer<Utf8> modelPath, Int32 nThreads);
typedef CrispembedLightOnOcrInitDart = Pointer<Void> Function(
    Pointer<Utf8> modelPath, int nThreads);

typedef CrispembedLightOnOcrFreeNative = Void Function(Pointer<Void> ctx);
typedef CrispembedLightOnOcrFreeDart = void Function(Pointer<Void> ctx);

typedef CrispembedLightOnOcrRecognizeNative = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    Int32 width,
    Int32 height,
    Int32 channels,
    Pointer<Int32> outLen);
typedef CrispembedLightOnOcrRecognizeDart = Pointer<Utf8> Function(
    Pointer<Void> ctx,
    Pointer<Uint8> pixels,
    int width,
    int height,
    int channels,
    Pointer<Int32> outLen);

// --- LoRA hot-swap (§12.6a) ---
typedef CrispembedSetLoraNative = Int32 Function(
    Pointer<CrispembedContext> ctx, Pointer<Utf8> adapterName);
typedef CrispembedSetLoraDart = int Function(
    Pointer<CrispembedContext> ctx, Pointer<Utf8> adapterName);

typedef CrispembedGetLoraNative = Pointer<Utf8> Function(
    Pointer<CrispembedContext> ctx);
typedef CrispembedGetLoraDart = Pointer<Utf8> Function(
    Pointer<CrispembedContext> ctx);

typedef CrispembedListLoraNative = Int32 Function(
    Pointer<CrispembedContext> ctx,
    Pointer<Pointer<Pointer<Utf8>>> outNames,
    Pointer<Int32> outCount);
typedef CrispembedListLoraDart = int Function(Pointer<CrispembedContext> ctx,
    Pointer<Pointer<Pointer<Utf8>>> outNames, Pointer<Int32> outCount);

// Typed schema decisions: context-owned UTF-8 JSON or null on failure.
typedef CrispembedDecideJsonNative = Pointer<Utf8> Function(
    Pointer<CrispembedContext>, Pointer<Utf8>);
typedef CrispembedDecideJson = Pointer<Utf8> Function(
    Pointer<CrispembedContext>, Pointer<Utf8>);

typedef CrispembedDecisionScoresNative = Int32 Function(
    Pointer<CrispembedContext>,
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    Int32,
    Int32,
    Pointer<Float>,
    Pointer<Float>);
typedef CrispembedDecisionScores = int Function(
    Pointer<CrispembedContext>,
    Pointer<Float>,
    Pointer<Float>,
    Pointer<Float>,
    int,
    int,
    Pointer<Float>,
    Pointer<Float>);

// Exact native layouts; do not substitute hand-computed allocation sizes.
final class CrispembedScanCleanupParamsFFI extends Struct {
  @Int32()
  external int deskew;
  @Int32()
  external int cropBorders;
  @Int32()
  external int whitenBackground;
  @Int32()
  external int binarize;
  @Int32()
  external int binarizeMethod;
  @Float()
  external double sauvolaK;
  @Int32()
  external int sauvolaWindow;
  @Int32()
  external int morphKernel;
  @Float()
  external double borderThreshold;
  @Float()
  external double deskewMaxAngle;
  @Int32()
  external int despeckle;
  @Float()
  external double despeckleThresh;
  @Int32()
  external int blackfilter;
  @Float()
  external double blackfilterThresh;
  @Int32()
  external int deskewConsensus;
}

final class CrispembedOcrStageFFI extends Struct {
  @Int32()
  external int sourceType;
  @Int32()
  // 20=qwen35_ocr; 21=ovisocr2 (format2); 22=ovisocr3 (format3).
  // 23=minicpm_ocr; 24=teleocr (CRISPEMBED_TELEOCR), 25=mineru25_pro
  // (CRISPEMBED_MINERU25_PRO), 26=oxr (CRISPEMBED_OXR), 27=lector, with explicit local models.
  external int engine;
  external Pointer<Utf8> modelA;
  external Pointer<Utf8> modelB;
  external Pointer<Utf8> modelC;
  @Int32()
  external int cleanupEnabled;
  @Int32()
  external int denoise;
  external CrispembedScanCleanupParamsFFI cleanup;
  @Float()
  external double detProbThreshold;
  @Float()
  external double detBoxThreshold;
  @Int32()
  external int detTargetShort;
  @Int32()
  external int detMaxSide;
  @Int32()
  external int detMinHeight;
  @Float()
  external double detWidthHeightRatio;
  @Int32()
  external int detMaxCandidates;
  @Int32()
  external int detDilation;
  @Int32()
  external int detScoreMode;
  @Int32()
  external int vlmMaxTokens;
  external Pointer<Utf8> vlmPrompt;
  @Int32()
  external int minChars;
  @Float()
  external double minConfidence;
  @Int32()
  external int pageSegmentation;
}

final class CrispembedOcrPipelineParamsFFI extends Struct {
  @Int32()
  external int router;
  @Int32()
  external int cleanupEnabled;
  @Int32()
  external int minChars;
  @Float()
  external double minConfidence;
  external Pointer<Utf8> detModel;
  external Pointer<Utf8> recModel;
  external Pointer<Utf8> nafnetModel;
  external Pointer<Utf8> srModel;
  external Pointer<Utf8> vlmModel;
  @Int32()
  external int vlmEngine;
  external Pointer<Utf8> punctModel;
  external Pointer<Utf8> lidModel;
  external Pointer<Utf8> truecaseModel;
  external Pointer<Utf8> tessModelDir;
  external Pointer<Utf8> layoutModel;
  external Pointer<Utf8> tableModel;
  external Pointer<Utf8> formulaModel;
  @Int32()
  external int routeTables;
  @Int32()
  external int routeFormulas;
  @Int32()
  external int imageTextFallback;
}

typedef CrispembedOcrInitStagesNative = Pointer<Void> Function(
    Int32,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<CrispembedOcrStageFFI>,
    Int32,
    Int32);
typedef CrispembedOcrInitStagesDart = Pointer<Void> Function(
    int,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<Utf8>,
    Pointer<CrispembedOcrStageFFI>,
    int,
    int);
typedef CrispembedOcrSetMaxNative = Void Function(Pointer<Void>, Int32);
typedef CrispembedOcrSetMaxDart = void Function(Pointer<Void>, int);
typedef CrispembedOcrGetMaxNative = Int32 Function(Pointer<Void>);
typedef CrispembedOcrGetMaxDart = int Function(Pointer<Void>);
typedef CrispembedOcrSetPromptNative = Int32 Function(
  Pointer<Void>,
  Pointer<Utf8>,
);
typedef CrispembedOcrSetPromptDart = int Function(Pointer<Void>, Pointer<Utf8>);
typedef CrispembedOcrSetGenerationNative = Int32 Function(
  Pointer<Void>,
  Float,
  Float,
  Float,
  Int32,
);
typedef CrispembedOcrSetGenerationDart = int Function(
  Pointer<Void>,
  double,
  double,
  double,
  int,
);
typedef CrispembedOcrGetGenerationNative = Int32 Function(
  Pointer<Void>,
  Pointer<Float>,
  Pointer<Float>,
  Pointer<Float>,
  Pointer<Int32>,
);
typedef CrispembedOcrGetGenerationDart = int Function(
  Pointer<Void>,
  Pointer<Float>,
  Pointer<Float>,
  Pointer<Float>,
  Pointer<Int32>,
);
typedef CrispembedOcrConfidenceNative = Pointer<Float> Function(
    Pointer<Void>, Pointer<Int32>);
typedef CrispembedOcrConfidenceDart = Pointer<Float> Function(
    Pointer<Void>, Pointer<Int32>);
typedef CrispembedOcrMeanNative = Float Function(Pointer<Void>);
typedef CrispembedOcrMeanDart = double Function(Pointer<Void>);

// Arabic document pipeline (optional native module).
typedef ArabicInitNative = Pointer<Void> Function(
    Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>,
    Pointer<Utf8>, Pointer<Utf8>, Int32, Pointer<Utf8>, Size);
typedef ArabicInit = Pointer<Void> Function(
    Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>,
    Pointer<Utf8>, Pointer<Utf8>, int, Pointer<Utf8>, int);
typedef NlpInitNative = Pointer<Void> Function(
    Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>,
    Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>, Int32, Pointer<Utf8>, Size);
typedef NlpInit = Pointer<Void> Function(
    Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>,
    Pointer<Utf8>, Pointer<Utf8>, Pointer<Utf8>, int, Pointer<Utf8>, int);
typedef ArabicProcessNative = Pointer<Utf8> Function(
    Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>, Size);
typedef ArabicProcess = Pointer<Utf8> Function(
    Pointer<Void>, Pointer<Utf8>, Pointer<Utf8>, int);
typedef ArabicFreeNative = Void Function(Pointer<Void>);
typedef ArabicFree = void Function(Pointer<Void>);
