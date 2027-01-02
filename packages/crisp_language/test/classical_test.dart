import 'dart:convert';

import 'package:crisp_language/crispnlp.dart';
import 'package:test/test.dart';

void main() {
  test(
    'classical stem classes preserve the neural tag and require matching evidence',
    () {
      const text = 'أوحي';
      final token = decodeCrispNlp(
        text,
        jsonEncode({
          'text': text,
          'entities': <Object?>[],
          'tokens': [
            {
              'text': text,
              'start': 0,
              'end': utf8.encode(text).length,
              'pos': 'ADJ',
              'segments': <String>[],
              'head': 0,
              'dep': 'root',
              'classical_rule': 'passive-revelation',
              'selected': 0,
              'analyses': [
                {'lex': 'أَوْحَى', 'diac': 'أُوْحِيَ', 'pos': 'verb'},
              ],
            },
          ],
        }),
      ).tokens.single;
      expect(crispNlpStemPos(token), 'VERB');
      expect(token.pos, 'ADJ');
      expect(
        classicalStemPos('مسكنه', 'relative-residence', 'noun', 'مَسْكَنُهُ'),
        'NOUN',
      );
      expect(
        classicalStemPos('منعمة', 'opposed-participles', 'adj', 'مُنَعَّمَةٌ'),
        'ADJ',
      );
      expect(
        classicalStemPos('منعمة', 'opposed-participles', 'noun', 'مُنَعَّمَةٌ'),
        isNull,
      );
      expect(
        classicalStemPos('منعمة', 'unknown', 'adj', 'مُنَعَّمَةٌ'),
        isNull,
      );
      expect(
        classicalStemPos('منعم', 'opposed-participles', 'adj', 'مُنَعَّمَةٌ'),
        isNull,
      );
    },
  );

  test('Ichkil is optional and applies only to classical Arabic', () async {
    final env = {
      'CRISPNLP_CLASSICAL': '1',
      'CRISPNLP_AR_MANIFEST': 'manifest.json',
      'CRISPNLP_AR_SHA256': 'a' * 64,
    };
    expect(
      await verifiedClassicalArabicArguments('ar', env),
      classicalArabicArguments('ar', env),
    );
    env['CRISPNLP_AR_ICHKIL'] = 'model.gguf';
    expect(await verifiedClassicalArabicArguments('la', env), isEmpty);
    expect(
      await verifiedClassicalArabicArguments('ar', {
        ...env,
        'CRISPNLP_CLASSICAL': '0',
      }),
      isEmpty,
    );
  });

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
