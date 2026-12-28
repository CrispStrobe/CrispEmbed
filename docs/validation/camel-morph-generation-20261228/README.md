# Native Arabic generation, ABI 4 — 2026-12-28

AR-LEX-03 in [CrispNLP's plan](https://github.com/CrispStrobe/CrispNLP/blob/main/PLAN.md#ar-lex-offline-lexical-services-arabic-first-multilingual).
The additive C API generates compatible prefix/stem/suffix combinations using
the same proven ALMOR parser, compatibility tables and feature merge/orthographic
rewrites as analysis. It does not create unattested lexemes, and uses no model
weights, probability tables or network. A lazy index is built only by generation,
and read-only after construction; existing analyzer-only calls are unchanged.

```sh
cmake -S tools/arabic_morph -B build-ar-morph
cmake --build build-ar-morph
ctest --test-dir build-ar-morph --output-on-failure
build-ar-morph/crispembed-ar-morph --db camel_morph_msa_v1.0.proofing.cmorph \
  --sha256 fc9d9109ddb5430da94def715df05b563cb37ffaec508f3514668ded19438909 \
  --generate قَال --features '{"pos":"verb","asp":"c","per":"2","num":"s","gen":"m","mod":"i"}'
```

Returns قُلْ with the requested features. The exact vocalized `lex` field
from the analyzer is the generation key. If the word has several lexemes,
call the generator separately; do not normalize away weak letters or hamza.
The filter uses actual CAMeL feature names (e.g. asp=p/i/c, vox=a/p,
mod=i/s/j, per=1/2/3, num=s/d/p, gen=m/f). The database may have more
values, including energetic imperatives. Missing lexical clitics use
database defaults. Impossible combinations return no forms. Missing
or unavailable features and result limits return errors rather than silently
presenting incomplete results. The binary profile lacks gloss/pattern fields;
use lexical data alongside it. No corpus attestation or historical accuracy
claim is made. Full reinflection (analyze a surface then preserve its
compatible features while changing selected values) is still a consumer step.

## Exact parity receipt

Linux x64, direct C++17 standalone build (GCC), the existing synthetic
text/binary/compact/disambiguator suite plus new generation controls passed:
default/explicit conjunction, compatible and incompatible suffixes, no
backoff, lexical suffix stripping, missing/unknown/duplicate features,
bad JSON and invalid UTF-8. Installed C ABI consumer accepts ABI >= 4.

- Data: [cstr/camel-morph-msa-v1.0](https://huggingface.co/cstr/camel-morph-msa-v1.0/tree/d5364e0), CC BY 4.0, NYU Abu Dhabi.
- Text: `noprob` SHA-256 `2dfbec413288e7da96723d7926c0e74f2e90ef6994c6f7e995a27a8df079ecff`.
- Binary: `proofing-bin` SHA-256 `fc9d9109ddb5430da94def715df05b563cb37ffaec508f3514668ded19438909`.
- MIT reference code: [CAMeL Tools commit 28e5100](https://github.com/CAMeL-Lab/camel_tools/tree/28e5100ad5923dd25425f95ec7131fc5f3feb17a), no builtin DBs or models.

| Profile | Full per-query feature-dictionary multiset parity | Nonempty queries | Analyses |
| --- | ---: | ---: | ---: |
| noprob text | 67/67 | 66 | 2,749 |
| proofing binary (reference projected to its 24 fields) | 67/67 | 66 | 2,749 |

Panel contains sound, hollow, weak-initial/final, hamzated, geminate,
quadriliteral, Form X verbs, an OOV case and nominal plural/case/state
queries, including attached definite article. Comparisons are of multisets,
not arbitrary upstream set iteration order.

Reproduce with `tools/arabic_morph/generation_parity.py --native-library
<standalone shared library> --text-db <noprob db> --binary-db <proofing cmorph>
--reference-checkout <pinned CAMeL Tools source>` (Python six installed).
It checks the input digests before comparison.

Independent morphological evaluation, larger stratified reference panels,
mobile/wasm qualification and a versioned SDK release are required before
app promotion. No new data upload is necessary for generation itself; existing
immutable bundles are used unchanged.
