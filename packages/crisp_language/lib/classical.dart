/// Portable offline morphology. The same source runs on the VM and web.
library;

import 'dart:convert';
import 'src/words.dart';
import 'src/crispnlp.dart' show decodeCrispNlp, CrispNlpResult;
export 'src/crispnlp.dart' show classicalStemPos;

part 'src/latin_rules.dart';
part 'src/latin_dependencies.dart';

const analysisVersion = '0.2.1';
const wordsRevision = 'e958a5bbc17327884dacfcfe8ec5df789a30eaa4';
typedef MarkEdit = ({int start, int end, String replacement});

class Reading {
  final String lemma, pos, features, form, citation, source;
  const Reading({
    required this.lemma,
    required this.pos,
    required this.features,
    required this.form,
    this.citation = '',
    this.source = 'edition',
  });
  factory Reading.fromWord(WordForm f, {String source = 'words'}) => Reading(
    lemma: f.lemma,
    pos: f.pos,
    features: f.features,
    form: f.form,
    citation: f.citation,
    source: source,
  );
  String get id => [
    source,
    lemma,
    pos,
    features,
    form,
    citation,
  ].map(Uri.encodeComponent).join('/');
  String? feature(String key) {
    for (final tag in features.split('|')) {
      if (tag.startsWith('$key=')) return tag.substring(key.length + 1);
    }
    return null;
  }

  Map<String, Object?> toJson() => {
    'id': id,
    'lemma': lemma,
    'pos': pos,
    'features': features,
    'form': form,
    'citation': citation,
    'source': source,
  };
}

class AnalysisToken {
  final String text;
  final int start, end, byteStart, byteEnd;
  final List<Reading> readings;
  final String? agreement, issue;
  final int? agreesWith;
  final List<String> syllables;
  final int? stress;
  final List<String> evidence;
  final Map<String, dynamic>? prediction;
  AnalysisToken._(
    this.text,
    this.start,
    this.end,
    this.byteStart,
    this.byteEnd,
    List<Reading> forms, {
    this.agreement,
    this.agreesWith,
    this.issue,
    this.syllables = const [],
    this.stress,
    this.evidence = const [],
    this.prediction,
  }) : readings = List.unmodifiable(forms);
  Reading? get preferred => readings.firstOrNull;
  List<String> get suggestions {
    final r = preferred;
    if (r == null) return const [];
    if (r.source == 'spelling') {
      return readings.map((x) => x.form).toSet().toList();
    }
    if (issue != 'agreement') return const [];
    return {
      for (final alt in inflectLatin(r.lemma))
        if (alt.pos == r.pos &&
            'Gender=${alt.feature("Gender")}' == agreement &&
            [
              'Case',
              'Number',
              'Degree',
              'Tense',
              'Voice',
              'VerbForm',
            ].every((k) => r.feature(k) == alt.feature(k)))
          alt.form,
    }.toList();
  }

  List<String> get headwords => {
    text,
    for (final r in readings) ...[
      r.lemma,
      if (r.citation.isNotEmpty) r.citation,
    ],
  }.toList();
  Map<String, Object?> toJson() => {
    'text': text,
    'start': start,
    'end': end,
    'byteStart': byteStart,
    'byteEnd': byteEnd,
    'readings': readings.map((r) => r.toJson()).toList(),
    'preferred': preferred?.id,
    'evidence': evidence,
    'ambiguous': readings.length > 1,
    'headwords': headwords,
    if (agreement != null) 'agreement': agreement,
    if (agreesWith != null) 'agreesWith': agreesWith,
    if (issue != null) 'issue': issue,
    if (issue != null) 'suggestions': suggestions,
    if (syllables.isNotEmpty) 'weights': syllables.map(latinWeight).toList(),
    if (syllables.isNotEmpty) 'syllables': syllables,
    if (stress != null) 'stress': stress,
    if (prediction != null) 'prediction': prediction,
  };
}

class LanguageAnalysis {
  final String text, language;
  final String? model;
  final List<AnalysisToken> tokens;
  LanguageAnalysis._(
    this.text,
    this.language,
    List<AnalysisToken> tokens,
    this.model,
  ) : tokens = List.unmodifiable(tokens);
  List<MarkEdit> changes({bool predict = false}) {
    if (language != 'la') return const [];
    return [for (final token in tokens) ..._marks(token, predict)];
  }

  String preview({bool predict = false}) {
    var at = 0;
    final result = StringBuffer();
    for (final e in changes(predict: predict)) {
      result
        ..write(text.substring(at, e.start))
        ..write(e.replacement);
      at = e.end;
    }
    return (result..write(text.substring(at))).toString();
  }

  Map<String, Object?> toJson() => {
    'version': analysisVersion,
    'language': language,
    'text': text,
    if (language == 'la') 'words': wordsRevision,
    if (model != null) 'model': model,
    'tokens': tokens.map((t) => t.toJson()).toList(),
  };
}

List<Reading> lookupLatin(String surface) =>
    wordForms(surface).map(Reading.fromWord).toList();

List<Reading> inflectLatin(String lemma) =>
    inflections(lemma).map(Reading.fromWord).toList();

/// Supplied readings and choices use the UTF-16 start of the exact occurrence.
/// Prediction offsets are UTF-8 bytes. Unaligned predictions are ignored.
LanguageAnalysis analyzeLatin(
  String text, {
  List<Map<String, dynamic>>? predictions,
  Map<int, Reading> supplied = const {},
  Map<int, String> choices = const {},
  String? model,
}) => _latin(text, predictions, supplied, choices, model);

/// Validate a native or WASM document. Preserve all original token fields.
LanguageAnalysis analyzePrediction(
  String language,
  String text,
  String json, {
  required String model,
}) {
  final parsed = decodeCrispNlp(text, json);
  final raw = (jsonDecode(json)['tokens'] as List).cast<Map<String, dynamic>>();
  if (language == 'la') {
    return analyzeLatin(text, predictions: raw, model: model);
  }
  return LanguageAnalysis._(text, language, [
    for (final (i, token) in parsed.tokens.indexed)
      AnalysisToken._(
        token.text,
        token.start,
        token.end,
        raw[i]['start'] as int,
        raw[i]['end'] as int,
        [
          if (token.classical case final c?)
            Reading(
              lemma: c.lemma,
              form: c.diac,
              pos: c.pos,
              features: '',
              source: 'classical',
            ),
          if (token.classical == null &&
              raw[i]['lemma'] is String &&
              raw[i]['lemma'] != '')
            Reading(
              lemma: raw[i]['lemma'] as String,
              form: token.text,
              pos: token.pos,
              features: '',
              source: 'model',
            ),
        ],
        prediction: raw[i],
        evidence: ['model', if (token.classical case final c?) c.rule],
      ),
  ], model);
}

/// The host decoder has already converted spans to UTF-16. Reconstruct the
/// byte coordinates in one pass so both prediction paths share alignment.
LanguageAnalysis analyzeLatinResult(
  String text,
  CrispNlpResult result, {
  required String model,
}) {
  final raw = <Map<String, dynamic>>[];
  int cursor = 0, bytes = 0;
  for (final token in result.tokens) {
    if (token.start < cursor ||
        token.end > text.length ||
        token.end <= token.start ||
        text.substring(token.start, token.end) != token.text) {
      throw const FormatException('Prediction does not match the document');
    }
    bytes += utf8.encode(text.substring(cursor, token.start)).length;
    final end = bytes + utf8.encode(token.text).length;
    raw.add({
      'text': token.text,
      'start': bytes,
      'end': end,
      'pos': token.pos,
      'head': token.head,
      'dep': token.dependency,
    });
    cursor = token.end;
    bytes = end;
  }
  return analyzeLatin(text, predictions: raw, model: model);
}

/// Resolve a broad gender label against attested readings of this surface.
/// Require the same paradigm and all other features. Return alternatives,
/// never a decision about which gender is intended in the sentence.
List<String> latinGenderOptions(Reading broad, Iterable<Reading> forms) {
  final gender = broad.feature('Gender');
  if (gender != null && gender != 'Com') return const [];
  if (broad.feature('Case') == null || broad.feature('Number') == null) {
    return const [];
  }
  final required = broad.features
      .split('|')
      .where((tag) => !tag.startsWith('Gender='))
      .toSet();
  final result = <String>{};
  for (final form in forms) {
    if (form.lemma != broad.lemma || form.pos != broad.pos) continue;
    final g = form.feature('Gender');
    if (g == null || !_specific.contains(g) || gender == 'Com' && g == 'Neut') {
      continue;
    }
    final tags = form.features
        .split('|')
        .where((tag) => !tag.startsWith('Gender='))
        .toSet();
    if (!tags.containsAll(required)) continue;
    // Some editions omit positive degree and the pronoun subclass.
    if (tags
        .difference(required)
        .any(
          (tag) =>
              tag != 'Degree=Pos' &&
              !(broad.pos == 'pron' && tag.startsWith('PronType=')),
        )) {
      continue;
    }
    result.add(g);
  }
  return List.unmodifiable(_specific.where(result.contains));
}
