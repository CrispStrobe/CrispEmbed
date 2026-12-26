import 'classical_glossary.dart';
import 'classical_rank.dart';

void expectOrder(List<int> actual, List<int> expected) {
  if (actual.join(',') != expected.join(',')) {
    throw StateError('Expected $expected, got $actual');
  }
}

void main() {
  const prophethood = [
    {'diac': 'أَلِنُبُوَّةٍ', 'pos': 'noun', 'cas': 'g', 'prc3': '>a_ques'},
    {'diac': 'النُّبُوَّةُ', 'pos': 'noun', 'cas': 'n'},
    {'diac': 'النُّبُوَّةِ', 'pos': 'noun', 'cas': 'g'},
  ];
  const ranks = [0, 1, 1];
  expectOrder(rankClassicalArabic('النبوة', prophethood, nativeRanks: ranks), [
    1,
    2,
    0,
  ]);
  expectOrder(
    rankClassicalArabic('ٱلنُّبُوَّة', prophethood, previousWord: 'فِي'),
    [2, 1, 0],
  );
  expectOrder(
    rankClassicalArabic(
      'النبوة',
      prophethood,
      nativeRanks: ranks,
      previousWord: 'صاحب',
      previousAnalyses: const [
        {'diac': 'صَاحِبٌ', 'pos': 'noun', 'stt': 'i'},
        {'diac': 'صَاحِبُ', 'pos': 'noun', 'stt': 'c'},
      ],
      previousNativeRanks: const [0, 0],
    ),
    [2, 1, 0],
  );
  expectOrder(
    rankClassicalArabic(
      'النبوة',
      prophethood,
      nativeRanks: ranks,
      previousWord: '.',
      previousAnalyses: const [
        {'diac': 'صَاحِبُ', 'pos': 'noun', 'stt': 'c'},
      ],
      previousNativeRanks: const [0],
    ),
    [1, 2, 0],
  );
  expectOrder(rankClassicalArabic('ألنبوة', prophethood, nativeRanks: ranks), [
    0,
    1,
    2,
  ]);
  if (classicalArabicGloss('نُبُوَّة') != 'prophethood / prophecy' ||
      classicalArabicGloss('شجرة') != null) {
    throw StateError('Unexpected classical glossary result');
  }
}
