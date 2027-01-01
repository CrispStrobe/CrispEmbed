part of '../classical.dart';

final _word = RegExp(
  r'[\p{Script=Latin}][\p{Script=Latin}\p{M}]*',
  unicode: true,
);
const _vowels = 'aeiouyAEIOUY', _long = 'āēīōūȳĀĒĪŌŪȲ';
String _plain(String s) => s
    .split('')
    .map((c) => _long.contains(c) ? _vowels[_long.indexOf(c)] : c)
    .join()
    .toLowerCase();

Iterable<MarkEdit> _marks(AnalysisToken token, bool predict) sync* {
  if (token.readings.isEmpty || token.preferred!.source == 'spelling') return;
  final word = token.text;
  final forms =
      predict ||
          token.evidence.contains('choice') ||
          token.evidence.contains('edition')
      ? token.readings.take(1)
      : token.readings;
  if (forms.any((r) => _plain(r.form) != _plain(word))) return;
  for (var i = 0; i < word.length; i++) {
    final index = _vowels.indexOf(word[i]);
    if (index < 0 ||
        (i + 1 < word.length &&
            RegExp(r'\p{M}', unicode: true).matchAsPrefix(word, i + 1) !=
                null)) {
      continue;
    }
    if (forms.every(
      (r) => r.form[i].toLowerCase() == _long[index].toLowerCase(),
    )) {
      yield (
        start: token.start + i,
        end: token.start + i + 1,
        replacement: _long[index],
      );
    }
  }
}

/// Case cues for unambiguous uses. Two-way spatial prepositions abstain.
String? governedLatinCase(String preceding) {
  final key = _plain(preceding);
  if (const {
    'apud',
    'ante',
    'ad',
    'contra',
    'inter',
    'per',
    'post',
    'propter',
  }.contains(key)) {
    return 'Acc';
  }
  if (const {'ab', 'a', 'cum', 'de', 'ex', 'e', 'pro', 'sine'}.contains(key)) {
    return 'Abl';
  }
  return null;
}

const _specific = {'Fem', 'Masc', 'Neut'};

/// Consider complete noun bundles only. Common gender is never neuter.
String? agreementGender(Reading modifier, Iterable<Reading> nouns) {
  if (modifier.pos != 'adj' && modifier.feature('VerbForm') != 'Part') {
    return null;
  }
  final c = modifier.feature('Case'), n = modifier.feature('Number');
  if (c == null || n == null) return null;
  final permitted = {
    for (final r in nouns)
      if (r.pos == 'noun' && r.feature('Number') == n && r.feature('Case') == c)
        r.feature('Gender'),
  };
  if (permitted.length != 1 || !_specific.contains(permitted.single)) {
    return null;
  }
  if (modifier.feature('Gender') == 'Com' && permitted.single == 'Neut') {
    return null;
  }
  return permitted.single;
}

/// Index of the only compatible inflection of the leading modifier.
/// Each neighbour contributes its full set of competing lexical readings.
int? latinModifierAgreement(
  List<Reading> ordered,
  Iterable<Iterable<Reading>> neighbours,
) {
  if (ordered.length < 2) return null;
  final lead = ordered.first;
  if (lead.pos != 'adj' && lead.feature('VerbForm') != 'Part') return null;
  final matches = <int>{};
  for (final nouns in neighbours) {
    if (nouns.isEmpty ||
        nouns.any((x) => x.pos != 'noun' || x.source == 'spelling')) {
      continue;
    }
    for (final (k, candidate) in ordered.indexed) {
      if (candidate.lemma != lead.lemma ||
          candidate.pos != lead.pos ||
          candidate.feature('VerbForm') != lead.feature('VerbForm')) {
        continue;
      }
      final g = agreementGender(candidate, nouns);
      if (g != null && {g, 'Com', null}.contains(candidate.feature('Gender'))) {
        matches.add(k);
      }
    }
  }
  return matches.singleOrNull;
}

final _variantSegments = RegExp(
  r'[ct]i(?=[aeou])|ae|oe|e|y|i|n(?=[pb])|ch|gi(?=[aeou])|u$',
);

/// One orthographic change, with no recursive rewrites. A candidate is
/// evidence only after dictionary lookup and checking for competing lemmas.
Iterable<String> latinSpellingVariants(String word) sync* {
  // Avoid turning an unknown name into an unrelated common word.
  if (word != word.toLowerCase()) return;
  final key = _plain(word);
  if (key.length < 5 || key.length > 48 || !RegExp(r'^[a-z]+$').hasMatch(key)) {
    return;
  }
  for (final m in _variantSegments.allMatches(key)) {
    final variants = switch (m[0]) {
      'e' => const ['ae', 'oe'],
      'ti' => const ['ci'],
      'ci' => const ['ti'],
      'y' || 'gi' => const ['i'],
      'i' => const ['y'],
      'n' => const ['m'],
      'ch' => const ['c'],
      'u' => const ['um'],
      _ => const ['e'],
    };
    for (final v in variants) {
      yield key.replaceRange(m.start, m.end, v);
    }
  }
  // A simplified consonant before a liquid can hide a geminate.
  for (final m in RegExp(r'[aeiou]([bcdfgpt])(?=[lr])').allMatches(key)) {
    yield key.replaceRange(m.end, m.end, m[1]!);
  }
  if (key.startsWith('h')) {
    yield key.substring(1);
  } else if ('aeiouy'.contains(key[0])) {
    yield 'h$key';
  }
  // Compare assimilated and unassimilated prefixes without recursion.
  if (RegExp(r'^sub[cfgpr]').hasMatch(key)) {
    yield key.replaceRange(2, 3, key[3]);
  } else if (RegExp(r'^sus[cpt]').hasMatch(key)) {
    yield 'sub${key.substring(2)}';
  } else if (RegExp(r'^com[aeiou]').hasMatch(key)) {
    yield 'com${key.substring(2)}';
  }
}

List<Reading> _lookup(String word) {
  final forms = wordForms(word);
  if (forms.isNotEmpty) return forms.map(Reading.fromWord).toList();
  final restored = <Reading>[];
  for (final variant in latinSpellingVariants(word)) {
    for (final f in wordForms(variant)) {
      restored.add(Reading.fromWord(f, source: 'spelling'));
    }
  }
  if (restored.map((r) => r.lemma).toSet().length != 1) return [];
  return restored.take(8).toList();
}

String _pos(String label) => switch (label) {
  'AUX' => 'verb',
  'PROPN' => 'name',
  'DET' => 'pron',
  'ADP' => 'prep',
  _ => label.toLowerCase(),
};

LanguageAnalysis _latin(
  String text,
  List<Map<String, dynamic>>? predictions,
  Map<int, Reading> supplied,
  Map<int, String> choices,
  String? model,
) {
  final tokens = <AnalysisToken>[];
  final raw = predictions ?? const <Map<String, dynamic>>[];
  final align = <(int, int, String), int>{};
  var last = 0;
  for (final (i, p) in raw.indexed) {
    final a = p['start'], b = p['end'], w = p['text'];
    if (a is! int || b is! int || w is! String || a < last || a >= b) {
      throw const FormatException('Invalid token span');
    }
    align[(a, b, w)] = i;
    last = b;
  }
  final modelToLocal = <int, int>{};
  final cache = <String, List<Reading>>{};
  int cursor = 0, bytes = 0;
  for (final match in _word.allMatches(text)) {
    final surface = match[0]!;
    bytes += utf8.encode(text.substring(cursor, match.start)).length;
    final end = bytes + utf8.encode(surface).length;
    final aligned = align[(bytes, end, surface)];
    if (aligned != null) modelToLocal[aligned] = tokens.length;
    final edition = supplied[match.start];
    final candidates = <String, Reading>{
      ?edition?.id: edition!,
      for (final r in cache.putIfAbsent(surface, () => _lookup(surface)))
        r.id: r,
    }.values.toList();
    tokens.add(
      AnalysisToken._(
        surface,
        match.start,
        match.end,
        bytes,
        end,
        candidates,
        prediction: aligned == null ? null : raw[aligned],
      ),
    );
    cursor = match.end;
    bytes = end;
  }
  bool adjacent(int left, int right) =>
      left >= 0 &&
      right < tokens.length &&
      right == left + 1 &&
      text.substring(tokens[left].end, tokens[right].start).trim().isEmpty;
  final output = <AnalysisToken>[];
  for (final (i, t) in tokens.indexed) {
    final p = t.prediction;
    final pos = _pos(p?['pos'] as String? ?? '');
    final previous = adjacent(i - 1, i)
        ? governedLatinCase(tokens[i - 1].text)
        : null;
    final expected =
        previous ??
        switch (p?['dep']) {
          'obj' => 'Acc',
          'nsubj' => 'Nom',
          'iobj' => 'Dat',
          'vocative' => 'Voc',
          _ => null,
        };
    int score(Reading r) =>
        (r.pos == pos ? 4 : 0) +
        (expected != null && r.feature('Case') == expected ? 2 : 0);
    final ordered = t.readings.toList();
    final evidence = <String>[];
    if (ordered.isNotEmpty) {
      final choice = choices[t.start];
      var top = ordered.indexWhere((r) => r.id == choice);
      if (top >= 0) {
        evidence.add('choice');
      } else if (supplied.containsKey(t.start)) {
        top = 0;
        evidence.add('edition');
      } else {
        top = 0;
        for (var j = 1; j < ordered.length; j++) {
          if (score(ordered[j]) > score(ordered[top])) top = j;
        }
        // Break a tie within the leading paradigm only. Inspect original
        // readings so that left and right neighbours behave symmetrically.
        final lead = ordered[top];
        if (predictions == null &&
            expected == null &&
            lead.source == 'words' &&
            ordered.length > 1 &&
            (lead.pos == 'adj' || lead.feature('VerbForm') == 'Part')) {
          final neighbours = <Iterable<Reading>>[];
          for (final j in [i - 1, i + 1]) {
            if (!(j < i ? adjacent(j, i) : adjacent(i, j))) continue;
            final noun = tokens[j];
            final selected = choices[noun.start];
            final nouns = selected != null
                ? noun.readings.where((x) => x.id == selected)
                : supplied.containsKey(noun.start)
                ? noun.readings.take(1)
                : noun.readings;
            neighbours.add(nouns);
          }
          final match = latinModifierAgreement(ordered, neighbours);
          if (match != null && match != top) {
            top = match;
            evidence.add('noun.agreement');
          }
        }
        if (p != null && ordered[top].pos == pos) evidence.add('model.pos');
        if (expected != null && ordered[top].feature('Case') == expected) {
          evidence.add(previous != null ? 'preposition' : 'model.role');
        }
      }
      ordered.insert(0, ordered.removeAt(top));
      evidence.add(ordered.first.source);
    }
    final r = ordered.firstOrNull;
    final head = modelToLocal[p?['head']];
    String? gender, issue;
    int? partner;
    if (r != null &&
        (r.pos == 'adj' || r.feature('VerbForm') == 'Part') &&
        r.source != 'spelling' &&
        !supplied.containsKey(t.start)) {
      for (final j in [i - 1, i + 1]) {
        if (!(j < i ? adjacent(j, i) : adjacent(i, j))) continue;
        final noun = tokens[j];
        if (predictions != null &&
            (p?['dep'] != 'amod' ||
                head != j ||
                noun.prediction?['pos'] != 'NOUN')) {
          continue;
        }
        if (predictions == null && noun.preferred?.pos != 'noun') continue;
        if (noun.preferred?.source == 'spelling') continue;
        final selected = choices[noun.start];
        final candidates = noun.readings.where(
          (x) => selected == null || x.id == selected,
        );
        final g = agreementGender(r, candidates);
        if (g == null) continue;
        if (partner != null) {
          partner = null;
          gender = null;
          issue = null;
          break;
        }
        partner = j;
        final own = r.feature('Gender');
        if (_specific.contains(own)) {
          if (own == g ||
              ordered.any(
                (other) =>
                    other.lemma == r.lemma &&
                    agreementGender(other, candidates) == g &&
                    {null, 'Com', g}.contains(other.feature('Gender')),
              )) {
            continue;
          }
          issue = 'agreement';
        }
        gender = 'Gender=$g';
      }
      if (gender != null) evidence.add('possible.agreement');
    }
    final syllables = latinSyllables(t.text);
    output.add(
      AnalysisToken._(
        t.text,
        t.start,
        t.end,
        t.byteStart,
        t.byteEnd,
        ordered,
        agreement: gender,
        issue: r?.source == 'spelling' ? 'spelling' : issue,
        agreesWith: gender == null ? null : partner,
        evidence: List.unmodifiable(evidence),
        syllables: syllables,
        stress: _accent(syllables),
        prediction: p,
      ),
    );
  }
  return LanguageAnalysis._(text, 'la', output, model);
}

/// Orthographic syllables. Leave irregular spelling and non-Latin marks alone.
List<String> latinSyllables(String text) {
  final plain = _plain(text);
  if (!RegExp(r'^[a-z]+$').hasMatch(plain)) return const [];
  final peaks = <(int, int)>[];
  for (int i = 0; i < plain.length; i++) {
    if (!'aeiouy'.contains(plain[i])) continue;
    if (i > 0 && plain[i - 1] == 'q' && plain[i] == 'u') continue;
    if (i == 0 &&
        plain.startsWith('i') &&
        plain.length > 1 &&
        'aeou'.contains(plain[1])) {
      continue;
    }
    final two =
        i + 1 < plain.length &&
        const {'ae', 'au', 'oe'}.contains(plain.substring(i, i + 2));
    peaks.add((i, i + (two ? 2 : 1)));
    if (two) i++;
  }
  if (peaks.isEmpty) return const [];
  final result = <String>[];
  int start = 0;
  for (var i = 1; i < peaks.length; i++) {
    final end = peaks[i].$1;
    final middle = plain.substring(peaks[i - 1].$2, end);
    final pair = RegExp(r'(qu|[bcdfgpt][lr]|[cpt]h)$').hasMatch(middle);
    final cut =
        end -
        (pair
            ? 2
            : middle.isEmpty
            ? 0
            : 1);
    result.add(text.substring(start, cut));
    start = cut;
  }
  return List.unmodifiable([...result, text.substring(start)]);
}

/// A heavy syllable may contain a short vowel. Never turn weight into a macron.
String latinWeight(String syllable) {
  if (syllable.isEmpty) return 'unknown';
  final s = syllable.toLowerCase();
  if (RegExp('[āēīōūȳ]|ae|au|oe').hasMatch(s) ||
      !_vowels.contains(s[s.length - 1])) {
    return 'heavy';
  }
  return 'unknown';
}

int? _accent(List<String> syllables) {
  if (syllables.isEmpty) return null;
  if (syllables.length <= 2) return 0;
  if (latinWeight(syllables[syllables.length - 2]) == 'heavy') {
    return syllables.length - 2;
  }
  return null;
}
