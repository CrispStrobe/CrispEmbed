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

Set<String> _terms(String text) => RegExp('[a-z]{4,}')
    .allMatches(text.toLowerCase().split(RegExp('[:"“]')).first)
    .map((m) => m[0]!)
    .where((w) => !_general.contains(w))
    .toSet();

/// A lexical lead for review, never a cross-dictionary identity. Require
/// an explicit part of speech and two discriminating content words shared
/// with the English gloss of the independently selected contextual reading.
String? relatedLatinSynset(
  String pos,
  String english,
  Iterable<String> definitions,
) {
  final tag = pos.toLowerCase();
  if (!const {'noun', 'verb', 'adj', 'adv'}.contains(tag)) return null;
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
