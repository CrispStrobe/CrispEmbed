import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'crispembed_bindings.dart';

/// Alignment method; the index is the C enum value.
enum WordAlignMethod {
  /// What the GGUF was converted for, else [simalign].
  auto,

  /// awesome-align: softmax or entmax over dot products, in both directions.
  awesome,

  /// SimAlign: matching on cosine similarity.
  simalign,
}

/// How awesome-align turns similarities into probabilities.
enum WordAlignExtraction { softmax, entmax15 }

/// SimAlign matching, from highest precision ([inter]) to highest recall
/// ([mwmf]); [fwd] and [rev] are the argmax per source and target token.
enum WordAlignMatching { inter, itermax, mwmf, fwd, rev }

/// One link between word [src] of the source and word [tgt] of the target.
class WordLink {
  final int src;
  final int tgt;

  /// 0 to 1: link probability (awesome-align) or `(cosine + 1) / 2` times
  /// the distortion penalty (SimAlign).
  final double score;
  const WordLink(this.src, this.tgt, this.score);

  @override
  String toString() => '$src-$tgt';
}

/// `crispembed_word_align_params` in the C header.
final class CrispembedWordAlignParamsFFI extends Struct {
  @Int32()
  external int method;
  @Int32()
  external int layer;
  @Int32()
  external int extraction;
  @Float()
  external double softmaxThreshold;
  @Int32()
  external int matching;
  @Int32()
  external int averageWords;
  @Float()
  external double distortion;
  @Int32()
  external int window;
}

/// `crispembed_word_link` in the C header.
final class CrispembedWordLinkFFI extends Struct {
  @Int32()
  external int src;
  @Int32()
  external int tgt;
  @Float()
  external double score;
}

typedef _DefaultParams = CrispembedWordAlignParamsFFI Function();
typedef _AlignNative = Int32 Function(
    Pointer<CrispembedContext>,
    Pointer<Pointer<Utf8>>,
    Int32,
    Pointer<Pointer<Utf8>>,
    Int32,
    Pointer<CrispembedWordAlignParamsFFI>,
    Pointer<Pointer<CrispembedWordLinkFFI>>);
typedef _Align = int Function(
    Pointer<CrispembedContext>,
    Pointer<Pointer<Utf8>>,
    int,
    Pointer<Pointer<Utf8>>,
    int,
    Pointer<CrispembedWordAlignParamsFFI>,
    Pointer<Pointer<CrispembedWordLinkFFI>>);
typedef _Error = Pointer<Utf8> Function(Pointer<CrispembedContext>);

/// Implementation of `CrispEmbed.alignWords`.
List<WordLink> alignWordsNative(
    DynamicLibrary lib,
    Pointer<CrispembedContext> ctx,
    List<String> srcWords,
    List<String> tgtWords,
    WordAlignMethod method,
    int? layer,
    WordAlignExtraction extraction,
    double? softmaxThreshold,
    WordAlignMatching matching,
    bool averageWords,
    double distortion,
    int window) {
  if (!lib.providesSymbol('crispembed_word_align')) {
    throw StateError('Word alignment needs a newer CrispEmbed library');
  }
  final defaults = lib.lookupFunction<_DefaultParams, _DefaultParams>(
      'crispembed_word_align_default_params');
  final align =
      lib.lookupFunction<_AlignNative, _Align>('crispembed_word_align');
  final error =
      lib.lookupFunction<_Error, _Error>('crispembed_word_align_error');

  return using((arena) {
    Pointer<Pointer<Utf8>> strings(List<String> words) {
      final out = arena<Pointer<Utf8>>(words.isEmpty ? 1 : words.length);
      for (var i = 0; i < words.length; i++) {
        out[i] = words[i].toNativeUtf8(allocator: arena);
      }
      return out;
    }

    final params = arena<CrispembedWordAlignParamsFFI>();
    params.ref = defaults();
    params.ref.method = method.index;
    params.ref.layer = layer ?? -1;
    params.ref.extraction = extraction.index;
    if (softmaxThreshold != null) {
      params.ref.softmaxThreshold = softmaxThreshold;
    }
    params.ref.matching = matching.index;
    params.ref.averageWords = averageWords ? 1 : 0;
    params.ref.distortion = distortion;
    params.ref.window = window;

    final links = arena<Pointer<CrispembedWordLinkFFI>>();
    final n = align(ctx, strings(srcWords), srcWords.length, strings(tgtWords),
        tgtWords.length, params, links);
    if (n < 0) throw StateError(error(ctx).toDartString());
    return List.generate(n, (i) {
      final link = (links.value + i).ref;
      return WordLink(link.src, link.tgt, link.score);
    });
  });
}
