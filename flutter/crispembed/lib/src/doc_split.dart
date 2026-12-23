import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

/// `crispembed_doc_split_document` in the C header.
final class CrispembedDocSplitDocumentFFI extends Struct {
  @Int32()
  external int firstPage;
  @Int32()
  external int lastPage;
  @Double()
  external double startProbability;
}

typedef _InitNative = Pointer<Void> Function(Pointer<Utf8>);
typedef _FreeNative = Void Function(Pointer<Void>);
typedef _FreeDart = void Function(Pointer<Void>);
typedef _TextNative = Pointer<Utf8> Function(Pointer<Void>);
typedef _CutNative = Double Function(Pointer<Void>);
typedef _CutDart = double Function(Pointer<Void>);
typedef _PageNative = Int32 Function(
    Pointer<Uint8>, Int32, Int32, Int32, Pointer<Uint8>);
typedef _PageDart = int Function(Pointer<Uint8>, int, int, int, Pointer<Uint8>);
typedef _FileNative = Int32 Function(Pointer<Utf8>, Pointer<Uint8>);
typedef _FileDart = int Function(Pointer<Utf8>, Pointer<Uint8>);
typedef _RunNative = Pointer<CrispembedDocSplitDocumentFFI> Function(
    Pointer<Void>,
    Pointer<Pointer<Utf8>>,
    Pointer<Uint8>,
    Int32,
    Double,
    Pointer<Int32>);
typedef _RunDart = Pointer<CrispembedDocSplitDocumentFFI> Function(
    Pointer<Void>,
    Pointer<Pointer<Utf8>>,
    Pointer<Uint8>,
    int,
    double,
    Pointer<Int32>);
typedef _ProbabilitiesNative = Pointer<Double> Function(
    Pointer<Void>, Pointer<Int32>);

/// One document found in a page stack. Page numbers start at 1 and both ends
/// are included.
class SplitDocument {
  final int firstPage;
  final int lastPage;
  final double startProbability;
  const SplitDocument(this.firstPage, this.lastPage, this.startProbability);

  @override
  String toString() =>
      'SplitDocument(pages $firstPage-$lastPage, p=$startProbability)';
}

/// Copy native documents; null means the native call failed or found none.
List<SplitDocument> copySplitDocuments(
        Pointer<CrispembedDocSplitDocumentFFI> found, int count) =>
    found == nullptr
        ? const []
        : [
            for (var i = 0; i < count; i++)
              SplitDocument(
                  found[i].firstPage, found[i].lastPage, found[i].startProbability)
          ];

/// The C ABI selects the model's own threshold with a negative cut.
double nativeSplitCut(double? cut) {
  if (cut == null) return -1;
  if (!(cut >= 0 && cut <= 1)) {
    throw ArgumentError.value(cut, 'cut', 'must be between 0 and 1');
  }
  return cut;
}

/// Split an ordered stack of pages into documents (native PageCleave port).
///
/// [modelPath] is the upstream `tiny.json` or its GGUF conversion.
class CrispDocSplit {
  /// Side of a prepared page square, in pixels.
  static const pageSize = 224;
  static const squareBytes = pageSize * pageSize;

  late final DynamicLibrary _lib;
  Pointer<Void> _ctx = nullptr;

  CrispDocSplit(String modelPath, {String? libPath}) {
    _lib = libPath != null
        ? DynamicLibrary.open(libPath)
        : Platform.isIOS
            ? DynamicLibrary.process()
            : DynamicLibrary.open(Platform.isWindows
                ? 'crispembed.dll'
                : Platform.isMacOS
                    ? 'libcrispembed.dylib'
                    : 'libcrispembed.so');
    final path = modelPath.toNativeUtf8();
    try {
      _ctx = _lib.lookupFunction<_InitNative, _InitNative>(
          'crispembed_doc_split_init')(path);
    } finally {
      malloc.free(path);
    }
    if (_ctx == nullptr) throw StateError(_error());
  }

  String _error() {
    final text = _lib.lookupFunction<_TextNative, _TextNative>(
        'crispembed_doc_split_error')(_ctx);
    return text == nullptr ? 'document splitting failed' : text.toDartString();
  }

  void _requireOpen() {
    if (_ctx == nullptr) throw StateError('document splitter is disposed');
  }

  /// Probability threshold stored in the model.
  double get defaultCut {
    _requireOpen();
    return _lib.lookupFunction<_CutNative, _CutDart>(
        'crispembed_doc_split_default_cut')(_ctx);
  }

  /// Reduce tightly packed 8-bit pixels (1 to 4 channels) to the 224 x 224 grey
  /// square the model reads.
  Uint8List prepare(Uint8List pixels, int width, int height, int channels) {
    _requireOpen();
    if (width < 1 ||
        height < 1 ||
        channels < 1 ||
        channels > 4 ||
        pixels.length != width * height * channels) {
      throw ArgumentError('Invalid page image dimensions or byte length');
    }
    final input = malloc<Uint8>(pixels.length);
    final output = malloc<Uint8>(squareBytes);
    try {
      input.asTypedList(pixels.length).setAll(0, pixels);
      final ok = _lib.lookupFunction<_PageNative, _PageDart>(
              'crispembed_doc_split_prepare_page')(
          input, width, height, channels, output);
      if (ok == 0) throw ArgumentError('Invalid page image');
      return Uint8List.fromList(output.asTypedList(squareBytes));
    } finally {
      malloc.free(input);
      malloc.free(output);
    }
  }

  /// Reduce an image file to one square.
  Uint8List prepareFile(String imagePath) {
    _requireOpen();
    final path = imagePath.toNativeUtf8();
    final output = malloc<Uint8>(squareBytes);
    try {
      final ok = _lib.lookupFunction<_FileNative, _FileDart>(
          'crispembed_doc_split_prepare_file')(path, output);
      if (ok == 0) throw ArgumentError('Cannot read page image: $imagePath');
      return Uint8List.fromList(output.asTypedList(squareBytes));
    } finally {
      malloc.free(path);
      malloc.free(output);
    }
  }

  /// Split the pages. [texts] holds each page's text, one line per newline.
  /// [squares] holds one prepared square per page; without it the result is much
  /// less accurate. A lower [cut] finds more documents.
  List<SplitDocument> split(List<String> texts,
      {List<Uint8List>? squares, double? cut}) {
    _requireOpen();
    final limit = nativeSplitCut(cut);
    final n = texts.length;
    if (n == 0) return const [];
    if (squares != null &&
        (squares.length != n || squares.any((s) => s.length != squareBytes))) {
      throw ArgumentError('squares must hold one prepared square per page');
    }
    final strings = calloc<Pointer<Utf8>>(n);
    final count = calloc<Int32>();
    Pointer<Uint8> images = nullptr;
    try {
      for (var i = 0; i < n; i++) {
        strings[i] = texts[i].replaceAll('\u0000', ' ').toNativeUtf8();
      }
      if (squares != null) {
        images = malloc<Uint8>(n * squareBytes);
        final all = images.asTypedList(n * squareBytes);
        for (var i = 0; i < n; i++) {
          all.setAll(i * squareBytes, squares[i]);
        }
      }
      final found = _lib.lookupFunction<_RunNative, _RunDart>(
          'crispembed_doc_split_run')(_ctx, strings, images, n, limit, count);
      if (found == nullptr) throw StateError(_error());
      return copySplitDocuments(found, count.value);
    } finally {
      for (var i = 0; i < n; i++) {
        if (strings[i] != nullptr) malloc.free(strings[i]);
      }
      calloc.free(strings);
      calloc.free(count);
      if (images != nullptr) malloc.free(images);
    }
  }

  /// Per page, the probability from the last [split] that it starts a document.
  List<double> get probabilities {
    _requireOpen();
    final count = calloc<Int32>();
    try {
      final values =
          _lib.lookupFunction<_ProbabilitiesNative, _ProbabilitiesNative>(
              'crispembed_doc_split_probabilities')(_ctx, count);
      return values == nullptr
          ? const []
          : List.of(values.asTypedList(count.value));
    } finally {
      calloc.free(count);
    }
  }

  void dispose() {
    if (_ctx == nullptr) return;
    _lib.lookupFunction<_FreeNative, _FreeDart>('crispembed_doc_split_free')(
        _ctx);
    _ctx = nullptr;
  }
}
