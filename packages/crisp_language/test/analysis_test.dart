import 'dart:convert';

import 'package:crisp_language/analysis.dart';
import 'package:test/test.dart';

void main() {
  test('portable analysis converts repeated UTF-8 token offsets to UTF-16', () {
    const source = '😀 قال قال';
    String response(int start) => jsonEncode({
      'text': source,
      'tokens': [
        {
          'text': 'قال',
          'start': start,
          'end': 18,
          'head': 0,
          'pos': 'VERB',
          'dep': 'root',
          'segments': ['قال'],
        },
      ],
      'entities': <Object>[],
    });
    final result = decodeCrispNlp(source, response(12));
    final token = result.tokens.single;
    expect(token.start, 7);
    expect(source.substring(token.start, token.end), 'قال');
    expect(() => decodeCrispNlp(source, response(13)), throwsFormatException);
  });

  test('all model choices have distinct local filenames', () {
    expect(
      CrispNlpModel.values.map((m) => m.filename).toSet(),
      hasLength(CrispNlpModel.values.length),
    );
    expect(languageInputLimit, 65536);
  });
}
