import 'package:crisp_language/classical.dart';
import 'package:test/test.dart';

void main() {
  final alone = analyzeLatin('magna').tokens.single;
  test('noun agreement ranks one attested modifier in either direction', () {
    for (final text in ['voce magna', 'magna voce']) {
      final result = analyzeLatin(text);
      final word = result.tokens.singleWhere((t) => t.text == 'magna');
      expect(word.evidence, contains('noun.agreement'));
      expect(word.preferred!.feature('Case'), 'Abl');
      expect(
        word.readings.map((r) => r.id),
        unorderedEquals(alone.readings.map((r) => r.id)),
      );
      expect(result.changes().any((c) => c.start == word.end - 1), isFalse);
    }
  });
  test('respect ambiguity, punctuation, prepositions and stronger sources', () {
    for (final text in ['magna terra', 'magna, voce', 'ad magna voce']) {
      expect(
        analyzeLatin(text).tokens.firstWhere((t) => t.text == 'magna').evidence,
        isNot(contains('noun.agreement')),
      );
    }
    const text = 'magna voce';
    final first = alone.preferred!;
    expect(
      analyzeLatin(text, choices: {0: first.id}).tokens.first.preferred!.id,
      first.id,
    );
    expect(
      analyzeLatin(text, supplied: {0: first}).tokens.first.preferred!.id,
      first.id,
    );
    expect(
      analyzeLatin(
        text,
        predictions: [
          {'start': 0, 'end': 5, 'text': 'magna', 'pos': 'ADJ', 'dep': 'nsubj'},
        ],
      ).tokens.first.preferred!.feature('Case'),
      'Nom',
    );
  });
}
