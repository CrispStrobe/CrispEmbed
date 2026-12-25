/// CrispEmbed — lightweight text embedding inference via ggml.
///
/// Supports dense, sparse (BGE-M3/SPLADE), ColBERT multi-vector,
/// and cross-encoder reranking — all on-device with GPU acceleration.
library crispembed;

export 'src/crispembed_bindings.dart';
export 'src/crispembed.dart';
export 'src/moedern_text.dart';
export 'src/math_ocr.dart';
export 'src/omr.dart';
export 'src/hmer_ocr.dart';
export 'src/bttr_ocr.dart';
export 'src/text_detect.dart';
export 'src/layout.dart';
export 'src/scan_cleanup.dart';
export 'src/systemone.dart';
export 'src/mineru.dart';
export 'src/oxr.dart';
export 'src/oxr_layout.dart';
export 'src/marker.dart';
export 'src/paddle_batch.dart';
export 'src/diacritizer.dart'
    show CrispDiacritizer, MarkedLetter, MarkedText, MarkedWord, MarkedWords;
export 'src/doc_split.dart' show CrispDocSplit, SplitDocument;
export 'src/word_align.dart'
    show WordAlignMethod, WordAlignExtraction, WordAlignMatching, WordLink;
