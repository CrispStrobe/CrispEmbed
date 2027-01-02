# crisp_language 0.2.1

Portable Dart analysis for CrispNLP, maintained in CrispEmbed. Includes the
MIT CrispOffice model catalog, native adapter and language utilities. Import
`package:crisp_language/classical.dart` for VM and browser analysis.
The model is optional and provided by the host. No dictionaries or model
weights are downloaded by this API.

* Use `lookupLatin` for direct readings and `inflectLatin` for generation.
  Rebuild with `python3 tool/words.py PATH_TO_WORDS` using the pinned
  [data and permissions](tool/words_NOTICE.md). The tables carry morphology
  and citation keys. Article selection and dictionary rights belong to clients.
* Use `analyzeLatin` for contextual ranking. Keys for supplied readings and
  choices are UTF-16 starts within this exact text. Persist the text identity
  together with the reading ID. All ranges are half-open. The first reading
  is a preference. Alternatives, spelling hypotheses and agreement cues
  remain visible. Review suggestions before accepting any edit.
* Pass a complete CrispNLP document to `analyzePrediction`. Latin words join
  on exact text and UTF-8 boundaries. The other languages retain raw token
  fields and optional selected Arabic morphology. Use `analyzeLatinResult`
  for decoded native results with UTF-16 spans.
* `changes()` proposes only shared or explicitly selected lengths.
  `predict: true` uses the preferred form. Quantities are partial and stress
  can be unknown. Orthographic weight alone never supplies a macron.
  Pass the original text and changes to crisp-diacritics `latinMarkChanges`
  for reversible editing. Keep verse scansion and edition overrides local.

Run `dart test` and `dart analyze`. Compare `dart tool/parity.dart` with
`dart compile js tool/parity.dart` in Chromium, optionally passing
`-Dprediction=JSON` to both compilers. From a committed checkout run
`python3 tool/sync.py /path/to/consumer` then repeat with `--check`.
The consumers pin the supplier package tree and every file digest for
offline workspace builds. Only workspace resolution is added.

Use `analysis.syntaxHints` for tentative zero-based Latin dependencies without
a supplied parse. For already ranked token streams call `latinDependencies`
with the preferred readings and separators. Missing links mean abstention.
These local case, agreement and single-verb heuristics are intended for
inspection. Keep the relation, head and evidence together and label them as
estimates. Prefer annotated and model-supplied dependency layers.
