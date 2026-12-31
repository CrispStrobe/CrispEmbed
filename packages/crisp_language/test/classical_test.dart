import 'dart:convert';

import 'package:crisp_language/crispnlp.dart';
import 'package:test/test.dart';

void main() {
  test('classical morphology requires an explicit Arabic bundle', () {
    expect(classicalArabicArguments('ar', {}), isEmpty);
    const flags = {'CRISPNLP_CLASSICAL': '1'};
    expect(classicalArabicArguments('la', flags), isEmpty);
    expect(() => classicalArabicArguments('ar', flags), throwsFormatException);
    final digest = 'a' * 64;
    expect(
      classicalArabicArguments('ar', {
        ...flags,
        'CRISPNLP_AR_MANIFEST': 'local file',
        'CRISPNLP_AR_SHA256': digest,
      }),
      ['--classical', '--manifest', 'local file', '--sha256', digest],
    );
  });
  test('preserve neural POS alongside selected Arabic morphology', () {
    const word = 'القبلة';
    String response(int selected) => jsonEncode({
      'text': word,
      'entities': <Object?>[],
      'tokens': [
        {
          'text': word,
          'start': 0,
          'end': utf8.encode(word).length,
          'head': 0,
          'dep': 'root',
          'segments': <String>[],
          'pos': 'PROPN',
          'classical_rule': 'prayer-direction',
          'selected': selected,
          'analyses': [
            <String, String>{},
            {
              'lex': 'قِبْلَة',
              'diac': 'القِبْلَةِ',
              'root': 'ق.ب.ل',
              'pos': 'noun',
            },
          ],
        },
      ],
    });
    final token = decodeCrispNlp(word, response(1)).tokens.single;
    expect(token.pos, 'PROPN');
    expect(token.classical?.lemma, 'قِبْلَة');
    expect(token.classical?.root, 'ق.ب.ل');
    expect(() => decodeCrispNlp(word, response(2)), throwsFormatException);
  });
}
