import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

final class _Letter extends Struct {
  @Uint32()
  external int inputOffset;
  @Uint32()
  external int inputLength;
  @Uint32()
  external int outputOffset;
  @Uint32()
  external int outputLength;
  @Float()
  external double probability;
  @Uint32()
  external int added;
}

final class _Result extends Struct {
  external Pointer<Uint8> text;
  @Size()
  external int textLength;
  external Pointer<_Letter> letters;
  @Size()
  external int letterCount;
}

typedef _OpenNative = Pointer<Void> Function(
    Pointer<Utf8>, Int32, Pointer<Utf8>, Size);
typedef _OpenDart = Pointer<Void> Function(
    Pointer<Utf8>, int, Pointer<Utf8>, int);
typedef _CloseNative = Void Function(Pointer<Void>);
typedef _CloseDart = void Function(Pointer<Void>);
typedef _LanguageNative = Pointer<Utf8> Function(Pointer<Void>);
typedef _RestoreNative = Int32 Function(
    Pointer<Void>, Pointer<Uint8>, Size, Uint32, Pointer<_Result>);
typedef _RestoreDart = int Function(
    Pointer<Void>, Pointer<Uint8>, int, int, Pointer<_Result>);
typedef _ResultFreeNative = Void Function(Pointer<_Result>);
typedef _ResultFreeDart = void Function(Pointer<_Result>);

/// One letter that the model labelled, with the marks after it. Offsets and
/// lengths count bytes in the UTF-8 of the input and of the result.
class MarkedLetter {
  final String text;
  final int inputOffset, inputLength, outputOffset, outputLength;

  /// Not calibrated.
  final double probability;

  /// Number of marks that were added.
  final int added;

  const MarkedLetter(this.text, this.inputOffset, this.inputLength,
      this.outputOffset, this.outputLength, this.probability, this.added);
}

class MarkedText {
  final String text;
  final List<MarkedLetter> letters;
  const MarkedText(this.text, this.letters);
}

/// Adds vowel points and accents to Hebrew or Arabic text; which of them
/// depends on the model. The letters never change: without the added marks, the
/// result is the input.
class CrispDiacritizer {
  late final DynamicLibrary _lib;
  Pointer<Void> _ctx = nullptr;

  /// [modelPath] is a GGUF file from `models/convert-diacritizer-to-gguf.py`.
  CrispDiacritizer(String modelPath, {int threads = 1, String? libPath}) {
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
    final error = calloc<Uint8>(256);
    try {
      _ctx = _lib.lookupFunction<_OpenNative, _OpenDart>(
          'crispembed_diacritizer_open')(path, threads, error.cast(), 256);
      if (_ctx == nullptr) {
        final bytes = error.asTypedList(256);
        throw StateError(utf8.decode(bytes.sublist(0, bytes.indexOf(0)),
            allowMalformed: true));
      }
    } finally {
      malloc.free(path);
      calloc.free(error);
    }
  }

  void _requireOpen() {
    if (_ctx == nullptr) throw StateError('diacritizer is disposed');
  }

  /// ISO 639 code, such as `he`.
  String get language {
    _requireOpen();
    return _lib
        .lookupFunction<_LanguageNative, _LanguageNative>(
            'crispembed_diacritizer_language')(_ctx)
        .toDartString();
  }

  /// Adds marks to [text]. Marks that are there stay, and the new ones agree
  /// with them; with [skipMarkedWords], words that have some are left as they
  /// are.
  MarkedText restore(String text, {bool skipMarkedWords = false}) {
    _requireOpen();
    // Greek as it is printed: grave accents, one accent in a word, NFC.
    final flags =
        (skipMarkedWords ? 1 : 0) | (language.startsWith('grc') ? 2 : 0);
    final data = utf8.encode(text);
    final input = malloc<Uint8>(data.length + 1);
    final result = calloc<_Result>();
    try {
      input.asTypedList(data.length).setAll(0, data);
      final status = _lib.lookupFunction<_RestoreNative, _RestoreDart>(
              'crispembed_diacritizer_restore')(
          _ctx, input, data.length, flags, result);
      if (status != 0) {
        throw StateError('the diacritizer failed (status $status)');
      }
      final r = result.ref;
      final bytes = Uint8List.fromList(r.text.asTypedList(r.textLength));
      return MarkedText(_decode(bytes), [
        for (var i = 0; i < r.letterCount; i++)
          _letter(bytes, (r.letters + i).ref),
      ]);
    } finally {
      _lib.lookupFunction<_ResultFreeNative, _ResultFreeDart>(
          'crispembed_diacritizer_result_free')(result);
      calloc.free(result);
      malloc.free(input);
    }
  }

  /// Like [utf8.decode], which leaves out a byte order mark at the beginning.
  static String _decode(Uint8List bytes) {
    var marks = 0;
    while (bytes.length >= marks * 3 + 3 &&
        bytes[marks * 3] == 0xEF &&
        bytes[marks * 3 + 1] == 0xBB &&
        bytes[marks * 3 + 2] == 0xBF) {
      marks++;
    }
    return '\uFEFF' * marks +
        utf8.decode(Uint8List.sublistView(bytes, marks * 3));
  }

  static MarkedLetter _letter(Uint8List bytes, _Letter l) => MarkedLetter(
      utf8.decode(Uint8List.sublistView(
          bytes, l.outputOffset, l.outputOffset + l.outputLength)),
      l.inputOffset,
      l.inputLength,
      l.outputOffset,
      l.outputLength,
      l.probability,
      l.added);

  void dispose() {
    if (_ctx == nullptr) return;
    _lib.lookupFunction<_CloseNative, _CloseDart>(
        'crispembed_diacritizer_close')(_ctx);
    _ctx = nullptr;
  }
}
