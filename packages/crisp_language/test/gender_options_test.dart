import 'package:crisp_language/classical.dart';
import 'package:test/test.dart';

void main() {
  test('common gender excludes neuter and keeps cases separate', () {
    const common = Reading(
      lemma: 'omnis',
      pos: 'adj',
      form: 'omnis',
      features: 'Case=Nom|Number=Sing|Gender=Com',
    );
    final options = latinGenderOptions(common, lookupLatin('omnis'));
    expect(options, unorderedEquals(['Masc', 'Fem']));
    expect(latinGenderOptions(common, lookupLatin('omnibus')), isEmpty);
    expect(latinGenderOptions(common, lookupLatin('bonus')), isEmpty);
  });
  test('preserve pronoun ambiguity and do not infer a concrete gender', () {
    const broad = Reading(
      lemma: 'is',
      pos: 'pron',
      form: 'eius',
      features: 'Case=Gen|Number=Sing|Person=3',
    );
    final forms = lookupLatin('eius');
    expect(
      latinGenderOptions(broad, forms),
      unorderedEquals(['Masc', 'Fem', 'Neut']),
    );
    expect(latinGenderOptions(forms.first, forms), isEmpty);
  });
}
