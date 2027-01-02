import 'package:crisp_language/classical.dart';
import 'package:test/test.dart';

void main() {
  const v = Reading(
    lemma: 'amo',
    form: 'amat',
    pos: 'verb',
    features: 'VerbForm=Fin|Number=Sing|Person=3|Voice=Act',
  );
  const n = Reading(
    lemma: 'puer',
    form: 'puer',
    pos: 'noun',
    features: 'Case=Nom|Number=Sing',
  );
  const o = Reading(
    lemma: 'ager',
    form: 'agrum',
    pos: 'noun',
    features: 'Case=Acc|Number=Sing',
  );
  const p = Reading(lemma: 'ad', form: 'ad', pos: 'prep', features: '');
  test('case governance excludes direct object and preserves word order', () {
    final hints = latinDependencies([p, o, v, n], [' ', ' ', ' ', '.']);
    expect(hints.map((h) => h?.relation), ['case', 'obl', 'root', 'nsubj']);
    expect(hints.map((h) => h?.head), [1, 2, null, 2]);
    expect(latinDependencies([n, v, o], [' ', ' ', '.']).last?.relation, 'obj');
  });
  test('ambiguous and disjoint clauses abstain', () {
    expect(latinDependencies([n, v, v], [' ', ' ', '.']), everyElement(isNull));
    expect(latinDependencies([n, v], ['. ', '']).first, isNull);
    expect(latinDependencies([n, n, v], [' ', ' ', '']).first, isNull);
    expect(() => latinDependencies([v], []), throwsArgumentError);
  });
}
