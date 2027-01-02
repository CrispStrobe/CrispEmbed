import 'dart:convert';

import 'nlp_preference.dart' if (dart.library.io) 'nlp_preference_io.dart';

const languageInputLimit = 64 * 1024;

/// Pinned GGUF checkpoints for the standard languages and optional analyses.
enum CrispNlpModel {
  arabic(
    'ar',
    'Arabic',
    10084288,
    '6fcaee43103c73cae18729925a4cc54a1da41c30be8da830f411b4226d7fb737',
  ),
  greek(
    'grc',
    'Ancient Greek',
    5646752,
    'db4ed959f12ca22289a5bfe1a7404a2b47ddb38e39f76b8fbb33df490f07094f',
  ),
  tafsirArabic(
    'ar-tafsir',
    'Qurʾanic Arabic',
    13985472,
    '99cf2d341f73c90a65ce2ce866e5effa9bd747185c6ea8a0b1cab64e241edd05',
  ),
  tafsirArabicEncoder(
    'ar-tafsir-encoder',
    'Qurʾanic Arabic (contextual)',
    13985472,
    'bff618aa977b1143dfcd96ae8aca63ac77de66601c3671ed43193ba1febc7cb9',
  ),
  hebrew(
    'he',
    'Hebrew',
    9336480,
    '2b4762f494addf495e0811684166f119d2d0f4504a9de3ea3be0af8d7637153d',
  ),
  biblicalHebrew(
    'he-biblical',
    'Biblical Hebrew',
    9336480,
    '5d4a479118fd9a5abfb781f27f88d4767a14e97d498eb6fa57e8778563c2f6f7',
  ),
  broaderBiblicalHebrew(
    'he-biblical-broader',
    'Biblical Hebrew (broader books)',
    9336480,
    '00d958169c004096387721fc891222f0fb75de8507d8d6c2d05d5b2eba6d6257',
  ),
  libraryBiblicalHebrew(
    'he-biblical-library',
    'Biblical Hebrew (31 books)',
    10949408,
    '6f9487fd1016bd6200d93e7e9914bcbf1180fa481c4cc3f532155cd34e3ac261',
  ),
  namesBiblicalHebrew(
    'he-biblical-library-names',
    'Biblical Hebrew (31 books, names)',
    11009664,
    '234ccea5b9310ad0e1586ceaf9eb9a051f216ef88385178b80c37ffab8e56baa',
  ),
  expandedBiblicalHebrew(
    'he-biblical-expanded',
    'Biblical Hebrew (expanded POS)',
    11009984,
    'cb07da2893a377c8cb7c91dc1f3b4995e2bd1d71c5b706ced9eebc32e2ef4b67',
  ),
  cliticBiblicalHebrew(
    'he-biblical-clitics',
    'Biblical Hebrew (clitics)',
    11636608,
    '8b07df28a77f446125eacdaa0c1b7a650b8ed8331c5a956e0365e2066e9ea30b',
  ),
  persian(
    'fa',
    'Persian',
    9401376,
    'a5c14372cc9359b6b77c2ca6e39d14116e6142ce6084bdf81eccf024728fa16d',
  ),
  latin(
    'la',
    'Latin',
    6107584,
    '11e420f236ba67bc17ea78ade712dbe297ccd3e616f036293b76cbb592391e85',
  );

  const CrispNlpModel(this.code, this.label, this._bytes, this._sha256);
  final String code;
  final String label;
  String get language => switch (this) {
    biblicalHebrew ||
    broaderBiblicalHebrew ||
    libraryBiblicalHebrew ||
    namesBiblicalHebrew ||
    expandedBiblicalHebrew ||
    cliticBiblicalHebrew => 'he',
    tafsirArabic || tafsirArabicEncoder => 'ar',
    _ => code,
  };
  final int _bytes;
  final String _sha256;

  static const _continued = {
    'ar': (
      variant: 'continued',
      size: 12970528,
      hash: '3414ccf4096f33f4ea9bc0c35de0274734c7c9c2e1d7bc9341bb28493582babd',
    ),
  };

  static const _distilled = {
    'he': (
      variant: 'distilled',
      size: 9336480,
      hash: '9755c059e8a95090d3c3492bf0b57569c58286ccd34946d20bd136e0173a8c9a',
    ),
    'fa': (
      variant: 'distilled',
      size: 9401376,
      hash: 'b0cdc57464ef69c17ee785f33f1dbd54d79764243121352f9e8f2f2033afaec4',
    ),
    'la': (
      variant: 'distilled',
      size: 6107584,
      hash: '6b52435c6663f52f38a70dbf51c921a7bac047ce29ae98a7abc1aa41cdcb63de',
    ),
    'ar': (
      variant: 'distilled',
      size: 12970528,
      hash: 'a6924808a59a4b6ad920eeedb60c0a0201230f3f58484a218685bb3e52d156fe',
    ),
  };

  static const _refinements = {
    'grc': (
      variant: 'expanded',
      size: 6737024,
      hash: 'fc904bcb519342154fd0e5465c97566530ede95bf3705ef48f1f42bb16d54cd1',
    ),
    'he': (
      variant: 'components',
      size: 9336480,
      hash: 'cfe18de674282c349ec758fe1318f8507895106c4b077c23e524e19ff7cfc8ac',
    ),
  };

  ({String variant, int size, String hash})? get _alternative =>
      (switch (this) {
        biblicalHebrew => (variant: 'biblical', size: _bytes, hash: _sha256),
        broaderBiblicalHebrew => (
          variant: 'biblical-broader',
          size: _bytes,
          hash: _sha256,
        ),
        libraryBiblicalHebrew => (
          variant: 'biblical-library',
          size: _bytes,
          hash: _sha256,
        ),
        namesBiblicalHebrew => (
          variant: 'biblical-library-names',
          size: _bytes,
          hash: _sha256,
        ),
        expandedBiblicalHebrew => (
          variant: 'biblical-expanded',
          size: _bytes,
          hash: _sha256,
        ),
        cliticBiblicalHebrew => (
          variant: 'biblical-clitics',
          size: _bytes,
          hash: _sha256,
        ),
        tafsirArabic => (variant: 'tafsir', size: _bytes, hash: _sha256),
        tafsirArabicEncoder => (
          variant: 'tafsir-encoder',
          size: _bytes,
          hash: _sha256,
        ),
        _ => null,
      }) ??
      (useContinuedNlp ? _continued[code] : null) ??
      (useDistilledNlp ? _distilled[code] : null) ??
      (useRefinedNlp ? _refinements[code] : null);
  int get bytes => _alternative?.size ?? _bytes;
  String get sha256 => _alternative?.hash ?? _sha256;
  String get filename => switch (this) {
    tafsirArabic => 'ar_v3_tafsir-mixed.gguf',
    tafsirArabicEncoder => 'ar_v3_tafsir-encoder-mixed.gguf',
    _ => '${language}_v3_${_alternative?.variant ?? "md"}-q8_0.gguf',
  };
  static const revision = '87678f0c067aca28ae0e8730777e9a775290ea35';
  static const _updated = 'b077e72a6a20e0814ed8a4982213e0e1cd4d6127/refinement';
  static const _distilledPath =
      '934d40a24a42e39d5a577bf756dae58f9e01f211/distilled';
  String get _path => switch (_alternative?.variant) {
    null => revision,
    'continued' => '534282385c96b41eda3925255e86c92f7f6634fc/followup',
    'distilled' => _distilledPath,
    'tafsir' => 'f6149b46a98e797c736fdaca165c133b1f2ba4a2/arabic-tafsir',
    'tafsir-encoder' =>
      '37aa8c6bb3e5b745f17bc8a626c0e55a4aced3a6/arabic-tafsir-encoder',
    'biblical' => 'a63f88828904e1e6f10325caf844c6f6d5e92772/hebrew-biblical',
    'biblical-broader' =>
      'a650cade6273683fc816c88e1c17a358e48e4afc/hebrew-biblical-broader',
    'biblical-library' =>
      'e5bacdab0d2fed429e0c82daaf8306572384284b/hebrew-biblical-library',
    'biblical-library-names' =>
      '411f3f9bb15480503872024e84037224106a1ba0/hebrew-biblical-library-names',
    'biblical-expanded' =>
      '81ff1d3c7c0d7964764e12e9c94fc7b253d7240e/hebrew-biblical-expanded',
    'biblical-clitics' =>
      '8e6f759c7c38dbd937db371765fded995a007165/hebrew-biblical-clitics',
    _ => _updated,
  };
  Uri get uri => Uri.https(
    'huggingface.co',
    '/cstr/CrispNLP-GGUF/resolve/$_path/$filename',
  );
}

typedef ClassicalReading = ({
  String diac,
  String lemma,
  String root,
  String pos,
  String rule,
});

/// Return lexical UPOS only for explicit, compatible classical selections.
/// Never change the neural token tag, segment tags or dependency tree.
String? classicalStemPos(String text, String rule, String pos, String form) {
  if (text.isEmpty || form.replaceAll(_arabicMarks, '') != text) return null;
  return switch ((rule, pos)) {
    ('passive-revelation', 'verb') => 'VERB',
    ('relative-residence', 'noun') => 'NOUN',
    ('opposed-participles', 'adj') => 'ADJ',
    _ => null,
  };
}

final _arabicMarks = RegExp('[ً-ْٰ]');

ClassicalReading? _classicalReading(Map<String, Object?> token) {
  final rule = token['classical_rule'];
  if (rule == null) return null;
  final analyses = token['analyses'];
  final selected = token['selected'];
  if (rule is String &&
      rule.isNotEmpty &&
      analyses is List &&
      selected is int &&
      selected >= 0 &&
      selected < analyses.length) {
    final row = analyses[selected];
    if (row case {
      'diac': final String diac,
      'lex': final String lemma,
      'pos': final String pos,
    }) {
      final root = row['root'];
      return (
        diac: diac,
        lemma: lemma,
        pos: pos,
        rule: rule,
        root: root is String && root != 'NTWS' && root != 'UNK' ? root : '',
      );
    }
  }
  throw const FormatException('Invalid classical reading');
}

typedef CrispNlpToken = ({
  ClassicalReading? classical,
  String text,
  int start,
  int end,
  String pos,
  String dependency,
  int head,
  List<String> segments,
  List<String> segmentPos,
});

/// The raw token tag remains available for linguistic comparisons.
String? crispNlpStemPos(CrispNlpToken token) {
  final reading = token.classical;
  if (reading == null) return null;
  return classicalStemPos(token.text, reading.rule, reading.pos, reading.diac);
}

typedef CrispNlpResult = ({List<CrispNlpToken> tokens, List<String> entities});

String formatCrispNlpSegments(CrispNlpToken token) => [
  for (final (i, part) in token.segments.indexed)
    token.segmentPos.isEmpty ? part : '$part (${token.segmentPos[i]})',
].join(' + ');

/// Interpret half-open UTF-8 byte ranges exactly once. Never search the source
/// by token value, which is ambiguous for repeated words and combining marks.
CrispNlpResult decodeCrispNlp(String source, String json) {
  final Object? doc = jsonDecode(json);
  if (doc is! Map<String, Object?> || doc['text'] != source) {
    throw const FormatException('Analysis text mismatch');
  }
  final offsets = <int, int>{0: 0};
  var bytes = 0;
  var units = 0;
  for (final rune in source.runes) {
    bytes += rune < 0x80
        ? 1
        : rune < 0x800
        ? 2
        : rune < 0x10000
        ? 3
        : 4;
    units += rune < 0x10000 ? 1 : 2;
    offsets[bytes] = units;
  }
  (int, int) span(Map<String, Object?> item) {
    final a = item['start'];
    final b = item['end'];
    if (a is int &&
        b is int &&
        a < b &&
        offsets.containsKey(a) &&
        offsets.containsKey(b)) {
      return (offsets[a]!, offsets[b]!);
    }
    throw const FormatException('Invalid UTF-8 span');
  }

  final tokens = doc['tokens'];
  final entities = doc['entities'];
  if (tokens is! List<Object?> || entities is! List<Object?>) {
    throw const FormatException('Invalid analysis');
  }
  final result = <CrispNlpToken>[];
  var previous = 0;
  for (final raw in tokens) {
    if (raw is! Map<String, Object?>) {
      throw const FormatException('Invalid token');
    }
    final (start, end) = span(raw);
    final text = source.substring(start, end);
    final head = raw['head'];
    final pos = raw['pos'];
    final dep = raw['dep'];
    final parts = raw['segments'];
    final tags = raw['segment_pos'];
    if (start < previous ||
        text != raw['text'] ||
        head is! int ||
        head < 0 ||
        head >= tokens.length ||
        pos is! String ||
        pos.isEmpty ||
        dep is! String ||
        parts is! List<Object?> ||
        parts.any((p) => p is! String) ||
        tags != null &&
            (tags is! List<Object?> ||
                parts.length < 2 ||
                tags.length != parts.length ||
                tags.any((tag) => tag is! String || tag.isEmpty) ||
                parts.join() != text)) {
      throw const FormatException('Invalid token fields');
    }
    previous = end;
    result.add((
      text: text,
      classical: _classicalReading(raw),
      start: start,
      end: end,
      pos: pos,
      dependency: dep,
      head: head,
      segments: parts.cast<String>(),
      segmentPos: tags is List<Object?> ? tags.cast<String>() : const [],
    ));
  }
  final names = <String>[];
  for (final raw in entities) {
    if (raw is! Map<String, Object?> || raw['label'] is! String) {
      throw const FormatException('Invalid entity');
    }
    final (start, end) = span(raw);
    names.add('${source.substring(start, end)} (${raw['label']})');
  }
  return (tokens: result, entities: names);
}

abstract interface class CrispNlpHost {
  bool get available;
  bool installed(CrispNlpModel model);
  Future<void> install(CrispNlpModel model);
  Future<CrispNlpResult> analyze(CrispNlpModel model, String text);
  void close();
}
