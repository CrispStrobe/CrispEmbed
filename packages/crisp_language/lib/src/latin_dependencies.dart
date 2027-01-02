part of '../classical.dart';

/// A tentative, zero-based link within the supplied tokens. Only roots
/// lack a head. These hints never replace an annotated or predicted parse.
typedef LatinLink = ({int? head, String relation, String evidence});

/// Estimate a small set of dependencies from ranked readings. Callers split
/// at passage boundaries and pass intervening punctuation in [after].
List<LatinLink?> latinDependencies(List<Reading?> forms, List<String> after) {
  if (forms.length != after.length) {
    throw ArgumentError('Expected one separator per reading');
  }
  final links = List<LatinLink?>.filled(forms.length, null);
  bool nominal(Reading? r) => const {'noun', 'name', 'pron'}.contains(r?.pos);
  final boundary = RegExp(r'[.,;:!?…\n]');
  for (var start = 0; start < forms.length;) {
    var end = start + 1;
    while (end < forms.length && !boundary.hasMatch(after[end - 1])) {
      end++;
    }
    final verbs = <int>[], subjects = <int>[], objects = <int>[];
    final governed = <int>[];
    for (var i = start; i < end; i++) {
      final r = forms[i];
      if (r == null || r.source == 'spelling') continue;
      // A host may encode person and mood without an explicit VerbForm.
      final form = r.feature('VerbForm');
      if (r.pos == 'verb' &&
          (form == 'Fin' ||
              form == null &&
                  r.feature('Person') != null &&
                  r.feature('Mood') != null)) {
        verbs.add(i);
      }
      if (!nominal(r)) continue;
      final c = r.feature('Case');
      if (i > start && forms[i - 1]?.pos == 'prep') {
        if (c == 'Acc' || c == 'Abl') {
          links[i - 1] = (head: i, relation: 'case', evidence: 'preposition');
          governed.add(i);
        }
        continue;
      }
      if (c == 'Nom') subjects.add(i);
      if (c == 'Acc') objects.add(i);
    }
    if (verbs.length == 1) {
      final root = verbs.single;
      final verb = forms[root]!;
      if (verb.lemma != 'sum' && verb.lemma != 'esse') {
        links[root] = (head: null, relation: 'root', evidence: 'single-finite');
        for (final n in governed) {
          links[n] = (head: root, relation: 'obl', evidence: 'governed-case');
        }
        if (subjects.length == 1) {
          final n = subjects.single;
          final noun = forms[n]!;
          if (verb.feature('Number') != null &&
              noun.feature('Number') == verb.feature('Number') &&
              (noun.feature('Person') ?? '3') == verb.feature('Person')) {
            links[n] = (head: root, relation: 'nsubj', evidence: 'agreement');
          }
        }
        if (objects.length == 1 && verb.feature('Voice') == 'Act') {
          links[objects.single] = (
            head: root,
            relation: 'obj',
            evidence: 'accusative',
          );
        }
      }
    }
    start = end;
  }
  return links;
}

extension LatinSyntax on LanguageAnalysis {
  /// Only for Latin input without a model parse.
  List<LatinLink?> get syntaxHints {
    if (language != 'la' || tokens.any((t) => t.prediction?['dep'] != null)) {
      return const [];
    }
    return latinDependencies(
      [for (final token in tokens) token.preferred],
      [
        for (var i = 0; i < tokens.length; i++)
          text.substring(
            tokens[i].end,
            i + 1 < tokens.length ? tokens[i + 1].start : text.length,
          ),
      ],
    );
  }
}
