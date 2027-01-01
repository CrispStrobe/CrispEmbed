/// Split the labelled synsets in one Latin WordNet TEI definition.
/// Retain the source labels, including optional bracketed identifiers.
final _label = RegExp(
  r'\[(noun|verb|adj|adv)(?: \[\d+\])?\]\s+',
  caseSensitive: false,
);

Iterable<String> latinSynsets(String definition) sync* {
  final starts = _label.allMatches(definition).map((m) => m.start).toList();
  if (starts.isEmpty || starts.first != 0) {
    yield definition;
    return;
  }
  for (var i = 0; i < starts.length; i++) {
    yield definition
        .substring(starts[i], i + 1 < starts.length ? starts[i + 1] : null)
        .trim();
  }
}

const _general = {
  'about',
  'after',
  'also',
  'another',
  'before',
  'being',
  'between',
  'could',
  'especially',
  'first',
  'from',
  'have',
  'having',
  'into',
  'itself',
  'like',
  'made',
  'make',
  'more',
  'most',
  'often',
  'other',
  'over',
  'person',
  'place',
  'someone',
  'something',
  'such',
  'than',
  'that',
  'their',
  'them',
  'there',
  'these',
  'thing',
  'things',
  'this',
  'through',
  'under',
  'used',
  'what',
  'when',
  'where',
  'which',
  'with',
  'without',
  'would',
};

// Collapse regular plurals and verb forms before counting distinctive
// words, including when a competing sense uses the singular.
String _termKey(String w) {
  if (w.length < 5 ||
      !w.endsWith('s') ||
      w.endsWith('ss') ||
      w.endsWith('us') ||
      w.endsWith('is')) {
    return w;
  }
  if (w.length >= 6 && w.endsWith('ies')) {
    return '${w.substring(0, w.length - 3)}y';
  }
  return w.substring(0, w.length - 1);
}

Set<String> _terms(String text) => RegExp('[a-z]{4,}')
    .allMatches(text.toLowerCase().split(RegExp('[:"“]')).first)
    .map((m) => m[0]!)
    .where((w) => !_general.contains(w))
    .map(_termKey)
    .where((w) => !_general.contains(w))
    .toSet();

/// Normalizes a grammatical part-of-speech tag (UPOS, English name, or WordNet
/// code) to a Latin WordNet synset label (`noun`, `verb`, `adj`, `adv`), or
/// returns `null` for unsupported classes including proper nouns.
String? latinWordNetPos(String pos) => switch (pos.trim().toLowerCase()) {
  'noun' || 'n' || 'subst' || 'substantive' => 'noun',
  'verb' || 'v' => 'verb',
  'adj' || 'adjective' || 'a' || 's' => 'adj',
  'adv' || 'adverb' || 'r' => 'adv',
  _ => null,
};

/// Returns the lowercase POS label (`noun`, `verb`, `adj`, `adv`) of a single
/// labelled Latin WordNet synset, or `null` if unlabelled.
String? latinSynsetPos(String synset) =>
    _label.matchAsPrefix(synset)?[1]?.toLowerCase();

/// Returns all labelled synsets in [definitions] whose POS matches [pos],
/// matching labels case-insensitively.
Iterable<String> latinSynsetsForPos(
  String pos,
  Iterable<String> definitions,
) sync* {
  final tag = latinWordNetPos(pos);
  if (tag == null) return;
  for (final s in definitions.expand(latinSynsets)) {
    if (latinSynsetPos(s) == tag) yield s;
  }
}

/// A lexical lead for review, never a cross-dictionary identity. Require
/// an explicit part of speech and two discriminating content words shared
/// with the English gloss of the independently selected contextual reading.
String? relatedLatinSynset(
  String pos,
  String english,
  Iterable<String> definitions,
) {
  final tag = latinWordNetPos(pos);
  if (tag == null) return null;
  final terms = _terms(english);
  final candidates = <String, Set<String>>{};
  for (final s in definitions.expand(latinSynsets)) {
    final label = _label.matchAsPrefix(s);
    if (label == null || label[1]!.toLowerCase() != tag) continue;
    final overlap = _terms(s.substring(label.end)).intersection(terms);
    if (overlap.isNotEmpty) candidates[s] = overlap;
  }
  final counts = <String, int>{};
  for (final overlap in candidates.values) {
    for (final word in overlap) {
      counts[word] = (counts[word] ?? 0) + 1;
    }
  }
  return candidates.keys
      .where((s) => candidates[s]!.where((w) => counts[w] == 1).length >= 2)
      .singleOrNull;
}
