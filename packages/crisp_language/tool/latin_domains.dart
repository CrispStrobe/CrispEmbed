import 'dart:convert';
import 'dart:io';
import 'package:crypto/crypto.dart';
import 'package:crisp_language/classical.dart';

const sources = {
  'classical': (
    'perseus',
    'e0e53fdcc8040a2a6d3b6e7b5dfa69fa35d355ce11cae0682b61e6848745d386',
  ),
  'biblical': (
    'proiel',
    'bd3d538cf242e8940f09247fd55dc8f9417706f88c6685edd3c0873ebcea05bc',
  ),
  'medieval': (
    'llct',
    '81d9f57de66d83303ad4df54a60cd445ac089b50070d369831a632b4cf948e64',
  ),
  'scholastic': (
    'ittb',
    '8c8d63ab7789537a4b38a2d06d3ad534ca227aa478afecf3049b286d93362149',
  ),
};
String fold(String s) =>
    s.toLowerCase().replaceAll('v', 'u').replaceAll('j', 'i');

Map<String, int> measure(String conllu, {required bool biblical}) {
  int cases = 0, correctCases = 0, gains = 0, losses = 0;
  int sentences = 0,
      eligible = 0,
      found = 0,
      top = 0,
      any = 0,
      unique = 0,
      aligned = 0,
      guessed = 0,
      spellingCorrect = 0;
  for (final block in conllu.trim().split(RegExp(r'\r?\n\r?\n'))) {
    final lines = const LineSplitter().convert(block);
    if (biblical &&
        !lines.any((l) => l.startsWith("# source = Jerome's Vulgate,"))) {
      continue;
    }
    final rows = [
      for (final line in lines)
        if (RegExp(r'^\d+\t').hasMatch(line)) line.split('\t'),
    ];
    if (rows.isEmpty) continue;
    if (rows.any((r) => r.length != 10)) {
      throw const FormatException('Expected ten CoNLL-U columns');
    }
    sentences++;
    final text = rows.map((r) => r[1]).join(' ');
    final tokens = {
      for (final t in analyzeLatin(text).tokens) (t.start, t.end): t,
    };
    int offset = 0;
    for (final row in rows) {
      final start = offset, end = start + row[1].length;
      offset = end + 1;
      if (row[2] == '_' ||
          row[3] == 'PUNCT' ||
          !RegExp(r'\p{Script=Latin}', unicode: true).hasMatch(row[1])) {
        continue;
      }
      eligible++;
      final t = tokens[(start, end)];
      final goldCase = RegExp(
        r'(?:^|\|)Case=([A-Za-z]+)(?:\||$)',
      ).firstMatch(row[5])?[1];
      if (goldCase != null &&
          (row[3] == 'ADJ' || row[5].contains('VerbForm=Part'))) {
        cases++;
        if (t != null && t.evidence.contains('noun.agreement')) {
          // Promotion preserves the previous leader in second place.
          final prior = t.readings[1].feature('Case');
          final current = t.preferred?.feature('Case');
          if (prior != goldCase && current == goldCase) gains++;
          if (prior == goldCase && current != goldCase) losses++;
        }
        if (t?.preferred?.source != 'spelling' &&
            t?.preferred?.feature('Case') == goldCase) {
          correctCases++;
        }
      }
      if (t == null) continue;
      aligned++;
      final lemmas = {
        for (final r in t.readings)
          if (r.source != 'spelling') fold(r.lemma),
      };
      if (lemmas.isEmpty) {
        if (t.readings.isNotEmpty) {
          guessed++;
          if (fold(t.readings.first.lemma) == fold(row[2])) spellingCorrect++;
        }
        continue;
      }
      found++;
      final gold = fold(row[2]);
      if (lemmas.first == gold) top++;
      if (lemmas.contains(gold)) any++;
      if (lemmas.length == 1) unique++;
    }
  }
  if (eligible == 0) throw const FormatException('No eligible words');
  return {
    'sentences': sentences,
    'eligible': eligible,
    'modifierCases': cases,
    'agreementCaseGains': gains,
    'agreementCaseLosses': losses,
    'modifierCaseCorrect': correctCases,
    'aligned': aligned,
    'lexical': found,
    'spellingOnly': guessed,
    'spellingCorrect': spellingCorrect,
    'unique': unique,
    'firstCorrect': top,
    'candidateCorrect': any,
  };
}

void main(List<String> args) {
  final check = args.length == 2 && args.last == '--charter-check';
  final root = Directory(check ? args.first : args.single);
  final results = <String, Object>{
    'analysis': analysisVersion,
    'words': wordsRevision,
  };
  for (final e in sources.entries) {
    final (id, hash) = e.value;
    final bytes = File('${root.path}/la_$id-ud-test.conllu').readAsBytesSync();
    if (sha256.convert(bytes).toString() != hash) {
      throw FormatException('Unexpected $id test data');
    }
    results[e.key] = measure(utf8.decode(bytes), biblical: id == 'proiel');
  }
  if (check) {
    final bytes = File('${root.path}/la_llct-ud-dev.conllu').readAsBytesSync();
    if (sha256.convert(bytes).toString() !=
        '040457f2e47265a5676c83ce236e1d625af41eda8f779812841e8ba84e28480c') {
      throw const FormatException('Unexpected LLCT development data');
    }
    results['charterCheck'] = measure(utf8.decode(bytes), biblical: false);
  }
  print(const JsonEncoder.withIndent('  ').convert(results));
}
