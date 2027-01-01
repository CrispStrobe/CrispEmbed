# Portable Latin lemma benchmark

From packages/crisp_language run the following with Dart 3.12 or newer. Keep the four CoNLL-U test files outside the repository. Respect the source terms, including the noncommercial conditions. Only aggregate counts are committed.

```sh
dir=$(mktemp -d)
fetch_test() {
  curl -fsSL "https://raw.githubusercontent.com/UniversalDependencies/UD_Latin-$1/$2/la_$3-ud-test.conllu" -o "$dir/la_$3-ud-test.conllu"
}
fetch_test Perseus 63aba6ffd132ea5c0f453cad901bbd4547e1e70a perseus
fetch_test PROIEL 56e6e8c8f6b1c6388dba17c807a9da19f6141b23 proiel
fetch_test LLCT df63d06c5a7788b457f50bf37526146e9225c27d llct
fetch_test ITTB 9d01db4e4d9b194ab1421a0a6fd4fa5b052c640f ittb
dart tool/latin_domains.dart "$dir" > "$dir/results.json"
diff -u tool/latin_domains.json "$dir/results.json"
```

Perseus (classical, CC BY-NC-SA 2.5) and PROIEL (Jerome’s Vulgate only, CC BY-NC-SA 3.0) credits are in [transfer_sources.json](../../../tools/nlp/transfer_sources.json). See [LLCT](https://github.com/UniversalDependencies/UD_Latin-LLCT) for medieval charter credits (CC BY-SA 4.0) and [ud_sources.json](../../../tools/nlp/ud_sources.json) for ITTB (scholastic, CC BY-NC-SA 3.0).

The runner checks each file hash, joins basic token forms with spaces per sentence and calls the shared analyzeLatin API with no gold hints. It compares exact spans using UTF-16 offsets. Eligible words contain a Latin letter, have a lemma and exclude punctuation. Missing spans, unknowns and spelling-only guesses stay in the denominator. The first lexical lemma and the set of all lexical candidates are scored separately after case folding and i/j, u/v normalization. Unique counts one distinct lexical lemma. Parts of these test sets informed earlier development. Use the results for regression tracking. They do not measure raw-text segmentation, parsing, sense accuracy or unseen generalization.

## Spelling hypotheses

The portable analyzer tries a single spelling change only after ordinary lookup finds nothing. It retains a suggestion when the matching inflections agree on one lemma. Uppercase input is excluded from this fallback to reduce proper-name collisions, which can also hide useful suggestions at sentence starts. An initial h, i/y, consonant assimilation, simplified consonants and missing final m are examples. No replacement is written into the source. These hypotheses do not supply automatic quantity marks.

The spellingOnly count includes words with spelling candidates and no lexical reading. spellingCorrect checks the suggested lemma against the same normalized gold lemma as the primary benchmark. The counts below compare the preceding snapshot at 9c167ebaf with the new rules. The four lexical totals for first choice and candidate coverage were unchanged.

| Sample | Earlier correct / proposed | Current correct / proposed |
|---|---:|---:|
| Perseus | 0 / 5 | 2 / 7 |
| PROIEL Vulgate | 0 / 0 | 1 / 1 |
| LLCT test | 269 / 280 | 751 / 754 |
| ITTB | 1 / 1 | 1 / 1 |
| LLCT dev | 294 / 301 | 788 / 800 |

LLCT test errors informed the changes. LLCT dev was scored after fixing the rules, using a distinct split from the same charter collection. Repeated formulas and shared vocabulary limit independence. These are counts of occurrences. They do not measure feature correctness or show that the writer intended a normalized spelling. In particular, Perseus has few suggestions and low agreement.

To repeat the additional charter comparison after fetching the four files above, run

```sh
curl -fsSL https://raw.githubusercontent.com/UniversalDependencies/UD_Latin-LLCT/df63d06c5a7788b457f50bf37526146e9225c27d/la_llct-ud-dev.conllu -o "$dir/la_llct-ud-dev.conllu"
dart tool/latin_domains.dart "$dir" --charter-check
```

## Adjacent noun agreement

The offline ranker only promotes an existing inflection of the leading adjective or participle when exactly one fits an adjacent noun. Explicit choices, edition readings, model predictions and preposition cues take precedence. No sentence parsing or sense choice is implied.

The denominator includes every adjective or participle with one gold case, including missed analyses. The metric compares only the leading case. Gains and losses compare the promoted case with the preceding leader on the same tokens.

| Test sample | Before | After | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Perseus | 655 / 1190 | 679 / 1190 | 27 | 3 |
| Vulgate | 448 / 591 | 460 / 591 | 12 | 0 |
| LLCT | 741 / 2398 | 758 / 2398 | 17 | 0 |
| ITTB | 1876 / 2838 | 1909 / 2838 | 35 | 2 |

These results describe the shared lexicon. Reader packs can contain different readings. WordNet suggestions use a separate two-term gloss overlap check, including simple English inflections. Its unit fixtures exercise ambiguity and abstention. These case scores do not estimate dictionary sense accuracy.
