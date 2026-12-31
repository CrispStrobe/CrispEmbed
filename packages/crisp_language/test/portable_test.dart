import 'dart:convert';
import 'package:crisp_language/classical.dart';
import 'package:test/test.dart';

void main() {
  test('offsets and choices belong to one occurrence', () {
    const text = '📜 legit legit';
    final t = analyzeLatin(text).tokens;
    expect([t.first.start, t.first.byteStart, t.last.start], [3, 5, 9]);
    final present = t.first.readings.firstWhere(
      (r) => r.feature('Tense') == 'Pres',
    );
    final perfect = t.first.readings.firstWhere(
      (r) => r.feature('Tense') == 'Perf',
    );
    expect(analyzeLatin(text).preview(), text);
    final a = analyzeLatin(
      text,
      supplied: {3: present},
      choices: {9: perfect.id},
    );
    expect(a.preview(), '📜 legit lēgit');
    expect(a.tokens.first.evidence, contains('edition'));
    expect(a.tokens.last.evidence, contains('choice'));
    expect(analyzeLatin('AMO a\u0304mo').preview(), 'AMŌ a\u0304mo');
  });
  test('portable lookup, ranking and proofing', () {
    final a = analyzeLatin('sine puella creavit');
    expect(a.tokens[1].preferred!.feature('Case'), 'Abl');
    expect(a.tokens.last.headwords, contains('creo'));
    expect(a.tokens.last.preferred!.feature('Tense'), 'Perf');
    expect(
      analyzeLatin('puella bonus').tokens.last.suggestions,
      contains('bona'),
    );
    for (final text in [
      'puella bona',
      'puella, bonus',
      'puella bonus puella',
    ]) {
      expect(analyzeLatin(text).tokens[1].issue, isNull);
    }
    expect(
      analyzeLatin(
        'creavit',
        predictions: [
          {'start': 0, 'end': 7, 'text': 'aliquid', 'pos': 'NOUN'},
        ],
      ).tokens.single.prediction,
      isNull,
    );
    expect(latinWeight('ter'), 'heavy');
    expect(analyzeLatin('terra').preview(), 'terra');
  });
  for (final entry in {
    'ar': 'كتاب',
    'fa': 'کتاب',
    'he': 'סֵפֶר',
    'grc': 'βιβλίον',
  }.entries) {
    test('preserve ${entry.key} model fields and byte spans', () {
      final w = entry.value;
      final doc = jsonEncode({
        'text': w,
        'tokens': [
          {
            'text': w,
            'start': 0,
            'end': utf8.encode(w).length,
            'pos': 'NOUN',
            'head': 0,
            'dep': 'root',
            'segments': <String>[],
            'lemma': w,
            'custom': true,
          },
        ],
        'entities': <Object?>[],
      });
      final t = analyzePrediction(
        entry.key,
        w,
        doc,
        model: 'fixture',
      ).tokens.single;
      expect(t.end, w.length);
      expect(t.byteEnd, utf8.encode(w).length);
      expect(t.prediction!['custom'], isTrue);
      expect(t.preferred!.lemma, w);
      expect(
        () => analyzePrediction(entry.key, 'x', doc, model: 'fixture'),
        throwsFormatException,
      );
    });
  }
}
