/// Bidirectional Latin morphology. Tables come from Whitaker's WORDS.
/// See tool/words.py for the source revision, permissions and generation.
library;

part 'words_endings.dart';
part 'words_stems1.dart';
part 'words_stems2.dart';

/// [lemma] is the dictionary headword. [citation] is the infinitive for
/// verbs when known. [form] marks selected predictable long vowels only.
/// Features are pipe-separated grammatical attributes, one reading per row.
typedef WordForm = ({
  String lemma,
  String pos,
  String features,
  String form,
  String citation,
});

const _fold = {
  'ā': 'a',
  'ă': 'a',
  'á': 'a',
  'à': 'a',
  'â': 'a',
  'æ': 'ae',
  'œ': 'oe',
  'ē': 'e',
  'ĕ': 'e',
  'é': 'e',
  'è': 'e',
  'ê': 'e',
  'ë': 'e',
  'ī': 'i',
  'ĭ': 'i',
  'í': 'i',
  'ì': 'i',
  'î': 'i',
  'ï': 'i',
  'j': 'i',
  'ō': 'o',
  'ŏ': 'o',
  'ó': 'o',
  'ò': 'o',
  'ô': 'o',
  'ū': 'u',
  'ŭ': 'u',
  'ú': 'u',
  'ù': 'u',
  'û': 'u',
  'ü': 'u',
  'v': 'u',
  'ȳ': 'y',
  'ý': 'y',
};
final _marks = RegExp('[^a-ik-uw-z]');
String _key(String value) => value.toLowerCase().replaceAllMapped(
  _marks,
  (m) =>
      _fold[m[0]] ??
      (m[0]!.codeUnitAt(0) >= 0x300 && m[0]!.codeUnitAt(0) <= 0x36f
          ? ''
          : m[0]!),
);

typedef _Ending = ({String text, String key, String features, int penalty});
typedef _Stem = ({
  String text,
  int bank,
  String lemma,
  String pos,
  String citation,
  int rank,
});

class _Lexicon {
  final stems = <String, List<_Stem>>{};
  final heads = <String, List<_Stem>>{};
  final _loaded = <String>{};
  final _lines = _endings.trimRight().split('\n');
  final _banks = <int, List<_Ending>>{};

  List<_Ending> endings(int bank) => _banks[bank] ??= [
    for (final token in _lines[bank].split(' ')) _ending(token),
  ];

  _Lexicon() {
    _load('');
  }

  void prepare(String key) {
    if (key.length >= 2) _load(key.substring(0, 2));
  }

  void _load(String prefix) {
    if (!_stems1.containsKey(prefix) && !_stems2.containsKey(prefix)) return;
    if (!_loaded.add(prefix)) return;
    for (final data in [_stems1[prefix], _stems2[prefix]]) {
      if (data == null) continue;
      for (final line in data.trimRight().split('\n')) {
        final fields = line.split(' ');
        final lemma = fields[2];
        final citation = fields[3].isEmpty ? lemma : fields[3];
        final head = _key(lemma);
        final alternate = _key(citation);
        for (var i = 4; i < fields.length; i++) {
          final token = fields[i];
          final split = token.indexOf(':');
          final text = token.substring(split + 1);
          final stem = (
            text: text,
            bank: int.parse(token.substring(0, split)),
            lemma: lemma,
            pos: fields[1],
            citation: citation,
            rank: int.parse(fields.first),
          );
          (stems[_key(text)] ??= []).add(stem);
          (heads[head] ??= []).add(stem);
          if (alternate != head) (heads[alternate] ??= []).add(stem);
        }
      }
    }
  }

  _Ending _ending(String token) {
    final fields = token.split(':');
    return (
      text: fields[1],
      key: _key(fields[1]),
      features: fields[2],
      penalty: int.parse(fields[0]),
    );
  }
}

final _lexicon = _Lexicon();
WordForm _form(_Stem stem, _Ending ending, String tail) => (
  lemma: stem.lemma,
  pos: stem.pos,
  citation: stem.citation,
  features: ending.features,
  form: stem.text + ending.text + tail,
);

/// All dictionary readings, including ambiguities. Common direct readings
/// precede rare variants and productive enclitic splits. No approximate
/// spelling correction or contextual disambiguation is performed here.
List<WordForm> wordForms(String word) {
  final key = _key(word.trim());
  if (key.isEmpty || key.length > 64) return const [];
  _lexicon.prepare(key);
  final scores = <WordForm, int>{};
  void lookup(String base, String tail) {
    for (var i = base.length; i >= 0; i--) {
      final stems = _lexicon.stems[base.substring(0, i)];
      if (stems == null) continue;
      final rest = base.substring(i);
      for (final stem in stems) {
        for (final ending in _lexicon.endings(stem.bank)) {
          if (ending.key != rest) continue;
          if (tail == 'cum' &&
              (stem.pos != 'pron' || !ending.features.contains('Case=Abl'))) {
            continue;
          }
          if (tail == 'met' && stem.pos != 'pron') continue;
          final value = _form(stem, ending, tail);
          final score =
              stem.rank * 2 +
              ending.penalty * 6 +
              (tail.isEmpty ? 0 : 24) +
              (ending.features.contains('Case=Nom') ||
                      ending.features.contains('PronType=Rel')
                  ? 0
                  : 1);
          if ((scores[value] ?? 100) > score) scores[value] = score;
        }
      }
    }
  }

  lookup(key, '');
  for (final tail in const ['que', 've', 'ne', 'cum', 'met']) {
    if (key.length >= tail.length + 2 && key.endsWith(_key(tail))) {
      lookup(key.substring(0, key.length - tail.length), tail);
    }
  }
  // Bucket by score to retain stable source order for ties.
  final ordered = <int, List<WordForm>>{};
  scores.forEach((value, score) => (ordered[score] ??= []).add(value));
  return [
    for (final score in ordered.keys.toList()..sort()) ...ordered[score]!,
  ];
}

/// Generate dictionary-based inflections for a headword or infinitive.
/// Homonyms are retained, e.g. both verbs with the headword lego.
List<WordForm> inflections(String lemma) {
  final key = _key(lemma.trim());
  _lexicon.prepare(key);
  final stems = _lexicon.heads[key];
  if (stems == null) return const [];
  return {
    for (final stem in stems)
      for (final ending in _lexicon.endings(stem.bank)) _form(stem, ending, ''),
  }.toList();
}
