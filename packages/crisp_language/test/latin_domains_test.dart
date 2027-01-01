import 'package:test/test.dart';
import '../tool/latin_domains.dart';

String row(String word, String lemma) =>
    '1\t$word\t$lemma\tVERB\t_\t_\t0\troot\t_\t_';

void main() {
  test('Only Vulgate rows count, missing analyses stay in the denominator', () {
    final data =
        "# source = Jerome's Vulgate, Matthew 1\n${row('creavit', 'creo')}\n\n# source = Other\n${row('creavit', 'wrong')}\n\n# source = Jerome's Vulgate, Matthew 2\n${row('non-verbum', 'verbum')}";
    final stats = measure(data, biblical: true);
    expect(stats['eligible'], 2);
    expect(stats['aligned'], 1);
    expect(stats['firstCorrect'], 1);
    expect(stats['candidateCorrect'], 1);
    expect(measure(data, biblical: false)['eligible'], 3);
  });
  test('Malformed and empty input cannot yield perfect scores', () {
    for (final input in ['', '1\tword']) {
      expect(() => measure(input, biblical: false), throwsFormatException);
    }
  });
}
