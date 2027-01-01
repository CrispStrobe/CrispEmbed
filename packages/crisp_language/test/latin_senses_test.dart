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
}
