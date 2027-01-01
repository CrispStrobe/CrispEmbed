import 'package:crisp_language/classical.dart';
import 'package:test/test.dart';

void main() {
  test(
    'single-change hypotheses preserve surface spans and withhold quantities',
    () {
      for (final (surface, lemma) in const [
        ('presbitero', 'presbyter'),
        ('abere', 'habeo'),
        ('inperandi', 'impero'),
        ('subcessoribus', 'successor'),
        ('manifestu', 'manifestus'),
        ('suscripsi', 'subscribo'),
        ('pegiorata', 'peioro'),
        ('comutationem', 'commutatio'),
      ]) {
        final a = analyzeLatin('📜 $surface');
        final t = a.tokens.single;
        expect(t.text, surface);
        expect([t.start, t.byteStart], [3, 5]);
        expect(t.issue, 'spelling', reason: surface);
        expect(t.readings.map((r) => r.source).toSet(), {'spelling'});
        expect(t.readings.map((r) => r.lemma).toSet(), {lemma});
        expect(a.changes(predict: true), isEmpty);
        expect(a.preview(), a.text);
      }
    },
  );
  test(
    'exclude competing lemmas, possible names, recursive changes and direct hits',
    () {
      for (final surface in [
        'eclesia',
        'Charram',
        'hynertiam',
        'creavit',
        'presbytero',
      ]) {
        expect(
          analyzeLatin(
            surface,
          ).tokens.single.readings.where((r) => r.source == 'spelling'),
          isEmpty,
          reason: surface,
        );
      }
      expect(latinSpellingVariants('foe123'), isEmpty);
      expect(latinSpellingVariants('e' * 49), isEmpty);
      expect(latinSpellingVariants('praesens'), isNot(contains('praaesens')));
    },
  );
  test('an edition reading remains preferred', () {
    const given = Reading(
      lemma: 'abere',
      pos: 'noun',
      features: '',
      form: 'abere',
    );
    final token = analyzeLatin('abere', supplied: {0: given}).tokens.single;
    expect(token.preferred, given);
    expect(token.issue, isNull);
  });
}
