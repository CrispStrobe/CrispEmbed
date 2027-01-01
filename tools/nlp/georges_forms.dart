// Export citation forms and the paradigms needed to distinguish homographs.
import 'dart:convert';
import 'dart:io';

import 'package:crisp_language/classical.dart';

Future<void> main(List<String> args) async {
  final scan = args.contains("--ocr");
  final verbs = <String, int>{};
  final words = <String>{};
  final checkedVerbs = <String>{};
  String? agreement(String features) {
    final parts = features.split('|');
    for (final (person, code) in [
      ('1', 'first'),
      ('2', 'second'),
      ('3', 'third'),
    ]) {
      if (!parts.contains('Person=$person')) continue;
      if (parts.contains('Number=Plur')) return '${code}plural';
      if (parts.contains('Number=Sing')) return '${code}singular';
    }
    return null;
  }

  final pattern = RegExp(r'\p{L}+', unicode: true);
  await for (final line in File(
    args.where((a) => a != "--ocr").single,
  ).openRead().transform(utf8.decoder).transform(const LineSplitter())) {
    final entry = jsonDecode(line) as Map<String, dynamic>;
    if (scan) {
      final text = (entry['ocr'] as String).replaceAll('-\n', '');
      words.addAll(pattern.allMatches(text).map((m) => m[0]!.toLowerCase()));
      continue;
    }
    if (entry['pos'] == 'VERB') {
      final lemma = entry['lemma'] as String;
      verbs[lemma] = (verbs[lemma] ?? 0) + 1;
    }
    for (final sense in entry['senses'] as List) {
      if (entry['pos'] == 'VERB' && sense['reviewed'] == true) {
        checkedVerbs.add(entry['lemma'] as String);
      }
      for (final text in sense['citations'] as List) {
        words.addAll(
          pattern.allMatches(text as String).map((m) => m[0]!.toLowerCase()),
        );
      }
    }
  }
  for (final word in words) {
    final readings = lookupLatin(word);
    if (scan) {
      if (readings.isNotEmpty) stdout.writeln(word);
      continue;
    }
    // Export only unambiguous personal pronoun forms. Nominative readings
    // are handled by agreement with the finite verb at query time.
    if (readings.isNotEmpty &&
        readings.every(
          (r) =>
              r.pos == 'pron' && r.features.split('|').contains('PronType=Prs'),
        )) {
      for (final r in readings) {
        final features = r.features.split('|');
        final person = agreement(r.features);
        if (person != null &&
            features.contains('Case=Acc') &&
            !features.contains('Gender=Neut') &&
            !features.contains('Reflex=Yes')) {
          stdout.writeln(jsonEncode(['', 'PERSONAL_ACC', word, person]));
        }
      }
    }
    if (readings.any((r) => r.features.split('|').contains('VerbForm=Inf'))) {
      stdout.writeln(jsonEncode(['', 'INF', word]));
    }
    for (final key
        in readings.map((r) => (r.lemma, r.pos.toUpperCase())).toSet()) {
      stdout.writeln(jsonEncode([key.$1, key.$2, word]));
    }
  }

  for (final lemma in checkedVerbs) {
    final finite = <String, Set<String>>{};
    for (final r in inflectLatin(lemma)) {
      final f = r.features.split('|');
      if (r.pos != 'verb' || !f.contains('VerbForm=Fin')) continue;
      final person = f.contains('Voice=Act') ? agreement(r.features) : null;
      (finite[r.form] ??= <String>{}).add(person ?? 'unknown');
    }
    for (final entry in finite.entries) {
      final person = entry.value.singleOrNull;
      if (person != null && person != 'unknown') {
        stdout.writeln(jsonEncode([lemma, 'ACTIVE_FIN', entry.key, person]));
      }
    }
  }

  for (final entry in verbs.entries.where((e) => e.value > 1)) {
    final forms = inflectLatin(entry.key)
        .where((r) => r.pos.toUpperCase() == 'VERB' && r.citation.isNotEmpty)
        .map((r) => (r.form, r.citation))
        .toSet();
    if (forms.map((f) => f.$2).toSet().length < 2) continue;
    for (final form in forms) {
      stdout.writeln(jsonEncode([entry.key, 'VERB', form.$1, form.$2]));
    }
  }
}
