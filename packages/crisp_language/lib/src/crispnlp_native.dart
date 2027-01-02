import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:isolate';

import 'package:crypto/crypto.dart';
import 'package:path/path.dart' as p;

import 'crispnlp.dart';

/// The executable is supplied by the administrator. Downloads only install data.
final class NativeCrispNlpHost implements CrispNlpHost {
  NativeCrispNlpHost({String? executable, required this.directory})
    : executable =
          executable ??
          Platform.environment['CRISPOFFICE_CRISP_AR'] ??
          p.join(
            File(Platform.resolvedExecutable).parent.path,
            Platform.isWindows ? 'crisp-ar.exe' : 'crisp-ar',
          );

  final String executable;
  final Directory directory;
  Process? _process;
  HttpClient? _client;
  bool _closed = false;

  @override
  bool get available =>
      p.isAbsolute(executable) && File(executable).existsSync();

  File _file(CrispNlpModel model) =>
      File(p.join(directory.path, model.filename));

  @override
  bool installed(CrispNlpModel model) => _file(model).existsSync();

  static Future<void> _verify(File file, CrispNlpModel model) async {
    await Isolate.run(() {
      if (FileSystemEntity.typeSync(file.path, followLinks: false) !=
              FileSystemEntityType.file ||
          file.lengthSync() != model.bytes ||
          sha256.convert(file.readAsBytesSync()).toString() != model.sha256) {
        throw const FormatException('Model verification failed');
      }
    });
  }

  @override
  Future<void> install(CrispNlpModel model) => _install(model, repair: false);

  /// Explicitly repair a broken installation. A normal analysis never downloads.
  Future<void> repair(CrispNlpModel model) => _install(model, repair: true);

  Future<void> _install(CrispNlpModel model, {required bool repair}) async {
    if (_closed || !p.isAbsolute(directory.path)) {
      throw StateError('Invalid model directory');
    }
    final file = _file(model);
    if (_client != null) throw StateError('A download is already running');
    void checkDestination() {
      final type = FileSystemEntity.typeSync(file.path, followLinks: false);
      if (type != FileSystemEntityType.file &&
          type != FileSystemEntityType.notFound) {
        throw const FormatException('Expected a regular model file');
      }
    }

    checkDestination();
    if (installed(model)) {
      try {
        await _verify(file, model);
        return;
      } on FormatException {
        if (!repair ||
            FileSystemEntity.typeSync(file.path, followLinks: false) !=
                FileSystemEntityType.file) {
          rethrow;
        }
      }
    }
    if (_closed || _client != null) throw StateError('Download unavailable');
    final client = _client = HttpClient()
      ..connectionTimeout = const Duration(seconds: 15);
    Directory? staging;
    try {
      await directory.create(recursive: true);
      final temp = staging = await directory.createTemp('download-');
      final partial = File(p.join(temp.path, model.filename));
      final request = await client.getUrl(model.uri);
      final response = await request.close().timeout(
        const Duration(seconds: 30),
      );
      if (response.statusCode != 200 || response.contentLength > model.bytes) {
        throw const HttpException('Invalid model response');
      }
      var received = 0;
      final sink = partial.openWrite();
      try {
        await for (final bytes in response.timeout(
          const Duration(seconds: 30),
        )) {
          received += bytes.length;
          if (received > model.bytes) {
            throw const FormatException('Model too large');
          }
          sink.add(bytes);
        }
      } finally {
        await sink.close();
      }
      await _verify(partial, model);
      if (_closed) throw StateError('Closed');
      checkDestination();
      if (installed(model) && !repair) {
        await _verify(file, model);
      } else {
        await partial.rename(file.path);
      }
    } finally {
      client.close(force: true);
      _client = null;
      await staging?.delete(recursive: true);
    }
  }

  @override
  Future<CrispNlpResult> analyze(CrispNlpModel model, String text) async {
    if (!available || _closed || _process != null) {
      throw StateError('CrispNLP unavailable');
    }
    final input = utf8.encode(text);
    if (input.length > languageInputLimit || text.contains('\u0000')) {
      throw const FormatException('Invalid input');
    }
    final file = _file(model);
    await _verify(file, model);
    if (_closed) throw StateError('Closed');
    final classical = await verifiedClassicalArabicArguments(
      model.language,
      Platform.environment,
    );
    if (_closed) throw StateError('Closed');
    final process = await Process.start(
      executable,
      [
        '--language',
        model.language,
        '--model',
        file.absolute.path,
        ...classical,
      ],
      // Older helpers require a positive flag. Preserve the operator's opt-out.
      environment: {
        'CRISPEMBED_ARABIC_NLP':
            Platform.environment['CRISPEMBED_ARABIC_NLP'] ?? '1',
      },
    );
    _process = process;
    if (_closed) process.kill(ProcessSignal.sigkill);
    try {
      Future<void> write() async {
        process.stdin.add(input);
        await process.stdin.close();
      }

      final values = await (
        process.exitCode,
        process.stdout.transform(utf8.decoder).join(),
        process.stderr.drain<void>(),
        write(),
      ).wait.timeout(const Duration(seconds: 45));
      if (values.$1 != 0 || _closed) throw StateError('Analysis failed');
      return decodeCrispNlp(text, values.$2);
    } catch (_) {
      process.kill(ProcessSignal.sigkill);
      rethrow;
    } finally {
      _process = null;
    }
  }

  @override
  void close() {
    _closed = true;
    _process?.kill(ProcessSignal.sigkill);
    _client?.close(force: true);
  }
}

/// Opt in only with a pinned local morphology bundle and an updated crisp-ar.
/// Leave model-only installs and other languages on the existing invocation.
List<String> classicalArabicArguments(
  String language,
  Map<String, String> env,
) {
  if (language != 'ar' || env['CRISPNLP_CLASSICAL'] != '1') return const [];
  final manifest = env['CRISPNLP_AR_MANIFEST'];
  final digest = env['CRISPNLP_AR_SHA256'];
  if (manifest == null ||
      manifest.trim().isEmpty ||
      digest == null ||
      !RegExp(r'^[0-9a-f]{64}$').hasMatch(digest)) {
    throw const FormatException(
      'Classical Arabic needs CRISPNLP_AR_MANIFEST and CRISPNLP_AR_SHA256',
    );
  }
  return ['--classical', '--manifest', manifest, '--sha256', digest];
}

/// Opt-in local vowel hints for crisp-ar. Never resolve a relative path
/// against an imported book. No model is downloaded by document analysis.
Future<List<String>> verifiedClassicalArabicArguments(
  String language,
  Map<String, String> env,
) async {
  final args = classicalArabicArguments(language, env);
  final path = env['CRISPNLP_AR_ICHKIL'];
  if (args.isEmpty || path == null) return args;
  const digest =
      '58512cdcb82777174786fee001cf03a6c81e527369ae2a4328e32a01070f19fd';
  final file = File(path);
  if (!file.isAbsolute ||
      !await file.exists() ||
      (await sha256.bind(file.openRead()).first).toString() != digest) {
    throw const FormatException(
      'CRISPNLP_AR_ICHKIL requires the absolute path to the verified Ichkil Q8 model',
    );
  }
  return [...args, '--diacritizer', file.path];
}
