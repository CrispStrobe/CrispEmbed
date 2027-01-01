import 'package:crisp_language/latin_senses.dart';
import 'package:test/test.dart';

void main() {
  const a = '[noun [32]] a bright morning star';
  const b = '[verb] shine with bright light';
  const c = '[noun] a light after sunset';
  test('preserve synset labels and separate homographs by grammar', () {
    expect(latinSynsets('$a $b $c'), [a, b, c]);
    expect(
      relatedLatinSynset('NOUN', 'I. bright morning star', ['$a $b $c']),
      a,
    );
    expect(relatedLatinSynset('PROPN', 'bright morning star', [a]), isNull);
    expect(latinSynsets('unmarked source'), ['unmarked source']);
  });
  test('withhold ambiguous, generic, example-only and unsupported matches', () {
    expect(
      relatedLatinSynset('NOUN', 'bright morning star light sunset', [a, c]),
      isNull,
    );
    expect(
      relatedLatinSynset('NOUN', 'bright morning', [a, '[noun] bright metal']),
      isNull,
    );
    expect(
      relatedLatinSynset('NOUN', 'morning star', [
        '[noun] plant; "morning star"',
      ]),
      isNull,
    );
    expect(
      relatedLatinSynset('NOUN', 'that which is used with something', [
        '[noun] that which is used with something',
      ]),
      isNull,
    );
  });
  test(
    'normalize full POS labels and match synset prefixes case-insensitively',
    () {
      expect(latinWordNetPos('adjective'), 'adj');
      expect(latinWordNetPos('ADVERB'), 'adv');
      expect(latinWordNetPos('n'), 'noun');
      expect(latinWordNetPos('v'), 'verb');
      expect(latinWordNetPos('PROPN'), isNull);
      expect(latinWordNetPos('name'), isNull);

      const mixed =
          '[Adj [12]] luminous shining bright [ADV] brightly clearly [Verb] shine brightly';
      expect(latinSynsetsForPos('adjective', [mixed]).toList(), [
        '[Adj [12]] luminous shining bright',
      ]);
      expect(latinSynsetsForPos('ADVERB', [mixed]).toList(), [
        '[ADV] brightly clearly',
      ]);
      expect(latinSynsetsForPos('PROPN', [mixed]).toList(), isEmpty);
      expect(
        relatedLatinSynset('adjective', 'I. luminous shining', [mixed]),
        '[Adj [12]] luminous shining bright',
      );
    },
  );
  test(
    'inflection supports a lead but cannot create two independent clues',
    () {
      const city = '[noun] fortified city walls';
      expect(relatedLatinSynset('n', 'cities with a wall', [city]), city);
      expect(relatedLatinSynset('n', 'wall walls', [city]), isNull);
      expect(
        relatedLatinSynset('n', 'cities with a wall', [
          city,
          '[noun] wall painting',
        ]),
        isNull,
      );
      expect(
        relatedLatinSynset('v', 'creates stars', ['[verb] create star']),
        '[verb] create star',
      );
      expect(
        relatedLatinSynset('n', 'places people', ['[noun] places people']),
        isNull,
      );
    },
  );
}
