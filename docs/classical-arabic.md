# Classical Arabic candidate ranking

The C++ pass in [classical.h](../src/nlp/classical.h) ranks existing CAMeL analyses.
It leaves the neural dependency graph and POS predictions intact. The selected
morphology supplies the lemma, root and pattern. A token with a supported
preference also has a `classical_rule` string. This is a reason for a
preference and carries no probability. The neural diacritizer output remains
separate. Without the option, the previous selection remains in effect.

## Native text

Build the [standalone helper](../tools/arabic_nlp/) and supply a local morphology
manifest and its SHA-256 digest. The usual morphology and document NLP gates
still apply. An optional Arabic GGUF supplies POS and dependency evidence.

```sh
crisp-ar --language ar --model "$model" --manifest "$manifest" --sha256 "$digest" --classical 'عن عقيدة كل فرقة'
```

The pass reads every token's first-pass selection before projecting new results.
Unvocalized Arabic spans stop at punctuation, sentence boundaries and printed
vowels. Morphological evidence can differ between a model and a reading pack.

## Existing analyses

Use `crisp-ar --rank-classical` for JSON Lines without loading weights or a
morphology database. Send one punctuation-free span per line, up to 4096 tokens
and 16 MiB. The caller supplies boundaries at editorial choices and punctuation.
Each token has `text`, an array of `analyses` with CAMeL string features, and
an optional zero-based `selected` baseline. Without a baseline the first
spelling-compatible candidate is used. The result has one pair per token.
The first value indexes the original analyses. A value of -1 means abstention.

Callers with token-aligned Universal POS predictions can supply the optional
string `upos` on each token. Use the neural prediction before candidate selection.
The native model supplies it automatically. For example, `ADP` followed by
`NOUN` can support فِي الجَنَّةِ when the first analysis has الجَنَّةُ.
The noun must retain its stem, lemma, gender and number. The rule skips
ambiguous indefinite construct heads. Further cues cover attached pronouns,
relative forms, قَدْ before a verb and negation following a conjunction.
Omit the field for untagged packs. No new model is required for those packs.

```json
[{"text":"لم","analyses":[{"diac":"لَمْ","pos":"part_neg"}]},{"text":"يحصل","analyses":[{"lex":"حَصَل","pos":"verb","mod":"i","diac":"يَحْصُلُ"},{"lex":"حَصَل","pos":"verb","mod":"j","diac":"يَحْصُلْ"}]}]
```

```json
[[0,"mood-governor"],[1,"jussive"]]
```

Native and Wasm callers can use `crispembed_nlp_rank_classical` with one
UTF-8 JSON span. Check for null on error. Copy the output and call
`crispembed_nlp_rank_free` exactly once. For large inputs allocate the
input bytes on the heap rather than the Emscripten stack.

## Scope

The native ranker covers quantified and nested constructs, counted periods,
adjective agreement, demonstratives with prepositions, adverbials, the prayer-direction sense of
القبلة, common verb moods, conditional إن and selected relative clauses.
It also handles selected verb frames and voice, particles governing the
accusative, and contextual senses of العالم. For standalone spans, supply
the final token's optional `after` punctuation and the first token's optional
`beforeComma` array of up to five preceding words for reported speech.
CrispFolio retains Dart rules for offline fallback and comparison. Agreement with a previous implementation
does not measure accuracy on unseen texts. Keep new rules and negative
controls in [the native tests](../tools/arabic_nlp/test_classical.cpp).
