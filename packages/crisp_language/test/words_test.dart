import 'package:crisp_language/src/words.dart';
import 'package:test/test.dart';

void reading(String word, String lemma, String pos, String expected) {
  final forms = wordForms(word);
  expect(
    forms.any(
      (form) =>
          form.lemma == lemma &&
          form.pos == pos &&
          expected.split('|').every(form.features.split('|').contains),
    ),
    isTrue,
    reason: '$word should allow $lemma ($pos, $expected). Got $forms',
  );
}

void main() {
  test('perfect preserves full person, voice, mood and citation', () {
    final form = wordForms('CREĀVIT').single;
    expect(form, (
      lemma: 'creo',
      citation: 'creare',
      form: 'creāvit',
      features:
          'Mood=Ind|Number=Sing|Person=3|Tense=Perf|VerbForm=Fin|Voice=Act',
      pos: 'verb',
    ));
    expect(wordForms('crea\u0304uit'), [form]);
    expect(inflections('creo'), contains(form));
    expect(inflections('creāre'), contains(form));
  });

  test('nominal ambiguity and five declensions', () {
    final earth = wordForms('terra');
    expect(earth.first.features, 'Case=Nom|Gender=Fem|Number=Sing');
    expect(
      earth.singleWhere((f) => f.features.contains('Case=Abl')).form,
      'terrā',
    );
    reading('terrarum', 'terra', 'noun', 'Case=Gen|Number=Plur');
    reading('virumque', 'vir', 'noun', 'Case=Acc|Number=Sing');
    reading('regis', 'rex', 'noun', 'Case=Gen');
    reading('regis', 'rego', 'verb', 'Person=2|Number=Sing');
    reading('maria', 'mare', 'noun', 'Case=Acc|Gender=Neut|Number=Plur');
    reading('manibus', 'manus', 'noun', 'Case=Dat|Number=Plur');
    reading('diebus', 'dies', 'noun', 'Case=Abl|Number=Plur');
    reading('diis', 'deus', 'noun', 'Case=Abl|Number=Plur');
  });

  test('common endings expand genders and degrees retain source lemma', () {
    for (final g in ['Masc', 'Fem']) {
      reading('omnis', 'omnis', 'adj', 'Case=Nom|Gender=$g|Number=Sing');
    }
    reading('omnia', 'omnis', 'adj', 'Case=Acc|Gender=Neut|Number=Plur');
    reading('meliorem', 'bonus', 'adj', 'Case=Acc|Degree=Cmp');
    reading('optima', 'bonus', 'adj', 'Degree=Sup');
    reading('duo', 'duo', 'num', 'NumType=Card');
  });

  test('pronoun classes, enclitics, and productive contractions', () {
    reading('mihi', 'ego', 'pron', 'Case=Dat|Person=1');
    reading('tecum', 'tu', 'pron', 'Case=Abl|Person=2');
    reading('eius', 'is', 'pron', 'Case=Gen|Person=3');
    reading('illa', 'ille', 'pron', 'Case=Nom|Gender=Fem');
    reading('cuius', 'qui', 'pron', 'Case=Gen|PronType=Rel');
    reading('quibusdam', 'quidam', 'pron', 'Case=Dat');
    reading('amasti', 'amo', 'verb', 'Tense=Perf|Person=2');
    reading('crearat', 'creo', 'verb', 'Tense=Pqp|Person=3');
    reading('amavitne', 'amo', 'verb', 'Tense=Perf|Person=3');
  });

  test('irregular paradigms, deponents and non-finite forms', () {
    expect(wordForms('sum').single.lemma, 'sum');
    reading('eramus', 'sum', 'verb', 'Person=1|Number=Plur|Tense=Imp');
    reading('fuerunt', 'sum', 'verb', 'Person=3|Number=Plur|Tense=Perf');
    reading('vis', 'volo', 'verb', 'Person=2');
    reading('tulit', 'fero', 'verb', 'Person=3|Tense=Perf');
    reading('fac', 'facio', 'verb', 'Mood=Imp');
    reading('loquitur', 'loquor', 'verb', 'Person=3|Voice=Pass');
    reading('amans', 'amo', 'verb', 'VerbForm=Part|Tense=Pres');
    reading('amandum', 'amo', 'verb', 'VerbForm=Ger|Case=Acc');
    reading('creatu', 'creo', 'verb', 'VerbForm=Sup');
    reading('audiant', 'audio', 'verb', 'Mood=Sub|Person=3');
    expect(wordForms('loquit').where((f) => f.lemma == 'loquor'), isEmpty);
  });

  test('both directions agree across irregular stem and prefix changes', () {
    for (final lemma in [
      'creo',
      'terra',
      'omnis',
      'bonus',
      'sum',
      'ego',
      'fero',
      'esse',
    ]) {
      final generated = inflections(lemma);
      expect(generated, isNotEmpty);
      for (final item in generated) {
        expect(wordForms(item.form), contains(item));
      }
    }
    expect(wordForms(''), isEmpty);
    expect(wordForms('xyz123'), isEmpty);
    expect(inflections('xyz123'), isEmpty);
  });
}
