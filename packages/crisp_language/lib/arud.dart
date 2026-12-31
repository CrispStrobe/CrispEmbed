/// Local Arabic metre inspection shared by the desktop editor and CLI.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:io';

typedef ArudRecord = Map<String, Object?>;

final class ArudVerse {
  ArudVerse._(this.line, this.text, this.report);

  final int line;
  final String text;
  final ArudRecord report;

  String get status => report['status'] as String;
  List<ArudRecord> get matches => _items('matches');
  List<ArudRecord> get review => _items('review');
  List<ArudRecord> _items(String key) =>
      (report[key] as List<Object?>? ?? const <Object?>[]).cast<ArudRecord>();

  String get description => switch (status) {
    'exact' => 'Exact metre match',
    'first' => 'Check the first half.',
    'second' => 'Check the second half.',
    'both' => 'Check both halves.',
    'incompatible' => 'The halves fit different metres.',
    'needs_vowels' => 'Add vowel marks to both halves.',
    'separator' => 'Separate the halves with # or three spaces.',
    _ => 'Invalid UTF-8 input.',
  };

  ArudRecord toJson() => {...report, 'line': line, 'text': text};

  static List<ArudVerse> parse(String text, String output) {
    final lines = const LineSplitter().convert(text);
    final rows = const LineSplitter().convert(output);
    if (rows.length != lines.length || rows.isEmpty) {
      throw const FormatException('Unexpected crisp-arud line count.');
    }
    return [
      for (final (i, row) in rows.indexed)
        ArudVerse._(i + 1, lines[i], _validate(jsonDecode(row))),
    ];
  }

  static ArudRecord _validate(Object? value) {
    const invalid = FormatException('Invalid crisp-arud response.');
    if (value is! ArudRecord) throw invalid;
    final status = value['status'];
    if (const {'separator', 'needs_vowels', 'invalid_utf8'}.contains(status)) {
      return {'status': status};
    }
    final matches = value['matches'];
    final review = value['review'];
    if (!const {
          'exact',
          'first',
          'second',
          'both',
          'incompatible',
        }.contains(status) ||
        value['first'] is! String ||
        value['second'] is! String ||
        value['ending'] is! String ||
        matches is! List<Object?> ||
        review is! List<Object?> ||
        (status == 'exact') != matches.isNotEmpty ||
        (matches.isNotEmpty && review.isNotEmpty)) {
      throw invalid;
    }
    for (final item in matches) {
      if (item case {
        'name': String _,
        'form': String _,
        'first': String _,
        'second': String _,
      }) {
        continue;
      }
      throw invalid;
    }
    for (final item in review) {
      if (item case {
        'name': String _,
        'form': String _,
        'half': 1 || 2,
        'position': final int position,
        'pattern': String _,
      } when position > 0) {
        continue;
      }
      throw invalid;
    }
    return value;
  }
}

/// One invocation per passage. Never passes verse text to a shell or argv.
final class ArudScanner {
  ArudScanner({String? executable})
    : executable =
          executable ??
          Platform.environment['CRISP_ARUD_EXECUTABLE'] ??
          'crisp-arud';
  final String executable;
  Process? _process;
  bool _closed = false;

  void close() {
    _closed = true;
    _process?.kill(ProcessSignal.sigkill);
  }

  Future<List<ArudVerse>> scan(String text) async {
    if (_closed || _process != null) throw StateError('Scanner unavailable.');
    final input = utf8.encode(text.replaceAll(RegExp(r'\r\n?'), '\n'));
    if (text.trim().isEmpty ||
        input.length > 65536 ||
        text.contains('\u0000')) {
      throw const FormatException('Provide non-empty text of at most 64 KiB.');
    }
    final process = await Process.start(executable, const []);
    if (_closed) {
      process.kill(ProcessSignal.sigkill);
      throw StateError('Scanner closed.');
    }
    _process = process;
    try {
      Future<void> write() async {
        process.stdin.add(input);
        await process.stdin.close();
      }

      final result =
          await (
            process.exitCode,
            process.stdout.transform(utf8.decoder).join(),
            process.stderr.drain<void>(),
            write(),
          ).wait.timeout(
            const Duration(seconds: 30),
            onTimeout: () {
              process.kill(ProcessSignal.sigkill);
              throw TimeoutException(
                'crisp-arud exceeded the 30 second limit.',
              );
            },
          );
      if (result.$1 != 0) throw StateError('crisp-arud failed.');
      return ArudVerse.parse(text, result.$2);
    } finally {
      _process = null;
    }
  }
}
