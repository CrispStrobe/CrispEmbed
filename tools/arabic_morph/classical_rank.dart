/// Orders CAMeL Morph analyses using local cues in classical Arabic prose.
///
/// The result contains candidate indices in best-first order. Every candidate
/// stays available, and ties use the model's original ordering when present.
List<int> rankClassicalArabic(
  String word,
  List<Map<String, String>> analyses, {
  List<int>? nativeRanks,
  String? previousWord,
  List<Map<String, String>> previousAnalyses = const [],
  List<int>? previousNativeRanks,
}) {
  final spelling = _spelling(word);
  final previous = _spelling(previousWord ?? '');
  final article = _hasArticle(spelling);
  final followsPreposition = _prepositions.contains(previous);
  final followsConstruct =
      article &&
      _likelyConstruct(previous, previousAnalyses, previousNativeRanks);
  final keys =
      [
        for (var index = 0; index < analyses.length; index++)
          (
            spelling: _spellingPenalty(spelling, article, analyses[index]),
            prepositionalCase: followsPreposition
                ? _casePenalty(analyses[index])
                : 0,
            native: nativeRanks?[index] ?? 0,
            constructCase: followsConstruct ? _casePenalty(analyses[index]) : 0,
            index: index,
          ),
      ]..sort((a, b) {
        final spelling = a.spelling.compareTo(b.spelling);
        if (spelling != 0) return spelling;
        final preposition = a.prepositionalCase.compareTo(b.prepositionalCase);
        if (preposition != 0) return preposition;
        final native = a.native.compareTo(b.native);
        if (native != 0) return native;
        final construct = a.constructCase.compareTo(b.constructCase);
        return construct == 0 ? a.index.compareTo(b.index) : construct;
      });
  return [for (final key in keys) key.index];
}

const _prepositions = {'من', 'إلى', 'عن', 'على', 'في'};

final _optionalMarks = RegExp(r'[ـً-ْٰ]');
final _article = RegExp(r'^(?:ال|[وفبك]ال|[وف]?لل)');
final _arabicWord = RegExp(r'^[ء-غف-ي]+$');

String _spelling(String word) => word
    .replaceAll('ا\u0653', 'آ')
    .replaceAll('ا\u0654', 'أ')
    .replaceAll('ا\u0655', 'إ')
    .replaceAll('و\u0654', 'ؤ')
    .replaceAll('ي\u0654', 'ئ')
    .replaceAll(_optionalMarks, '')
    .replaceAll('ٱ', 'ا');

bool _hasArticle(String word) => _article.hasMatch(word);

bool _nominal(Map<String, String> analysis) {
  final pos = analysis['pos'] ?? '';
  return pos == 'noun' ||
      pos.startsWith('noun_') ||
      pos == 'adj' ||
      pos.startsWith('adj_');
}

bool _likelyConstruct(
  String word,
  List<Map<String, String>> analyses,
  List<int>? ranks,
) {
  if (ranks == null ||
      ranks.isEmpty ||
      !_arabicWord.hasMatch(word) ||
      _hasArticle(word)) {
    return false;
  }
  final best = ranks.reduce((a, b) => a < b ? a : b);
  var hasConstruct = false;
  for (var index = 0; index < analyses.length; index++) {
    final analysis = analyses[index];
    if (ranks[index] != best) continue;
    if (!_nominal(analysis)) return false;
    final enclitic = analysis['enc0'] ?? '0';
    if (analysis['stt'] == 'c' &&
        (enclitic == '0' || enclitic == 'na') &&
        _spelling(analysis['diac'] ?? '') == word) {
      hasConstruct = true;
    }
  }
  return hasConstruct;
}

int _spellingPenalty(String word, bool article, Map<String, String> analysis) {
  if (article && analysis['prc3'] == '>a_ques') return 2;
  final diac = analysis['diac'];
  return diac == null || _spelling(diac) != word ? 1 : 0;
}

int _casePenalty(Map<String, String> analysis) {
  if (!_nominal(analysis)) return 1;
  return switch (analysis['cas']) {
    'g' => 0,
    'n' || 'a' => 2,
    _ => 1,
  };
}
