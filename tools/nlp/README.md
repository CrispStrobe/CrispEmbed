# Preparing UD supervision for CrispEmbed

`prepare_ud.py` projects reviewed CoNLL-U snapshots to the surface-token
format accepted by [fit.py](../arabic_nlp/fit.py) and
[eval_ar.py](../arabic_nlp/eval_ar.py). It requires Python 3.9 or later and
uses the standard library.

Download the exact files listed in [ud_sources.json](ud_sources.json) from
`https://raw.githubusercontent.com/<repository>/<revision>/<filename>`.
Preserve the filenames and original bytes. Run corpus preparation and tests on
hosted CI or an authorized remote worker.

```sh
python tools/nlp/prepare_ud.py train iahlt-knesset ./sources ./he-fit.jsonl
python tools/nlp/prepare_ud.py eval iahlt-knesset ./sources ./he-test.jsonl
python tools/nlp/prepare_ud.py eval padt ./sources ./ar-padt-test.jsonl
python -m unittest discover -s tools/nlp
```

The `train` command reads only the pinned train and development splits and
requires an approved attribution-only or public-domain license. The `eval`
command reads only the pinned test split and emits rows labeled `test`.
Unknown source IDs and changed input bytes fail before output is written.
Keep the accompanying `*.receipt.json` with the data for attribution, digests,
split and projection counts. Match `output_sha256` to the JSONL file before
reusing the receipt.

## Reviewed sources

| Source ID | Edition and use |
| --- | --- |
| `iahlt-knesset` | [First-party Hebrew IAHLT Knesset snapshot](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/tree/604cb05eacc95e2fc83a5b7b888815f22953b829), [CC BY 4.0](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/blob/604cb05eacc95e2fc83a5b7b888815f22953b829/COPYING). Use its paired `-ne-ud-` CoNLL-U and BIOSE files. Credit IAHLT and the contributors listed in the upstream README. |
| `padt` | [Pinned UD Arabic PADT test split](https://github.com/UniversalDependencies/UD_Arabic-PADT/tree/30c8a6fc7f16adee5b2986632d3786b56aef2e6c), [CC BY-NC-SA 3.0](https://github.com/UniversalDependencies/UD_Arabic-PADT/blob/30c8a6fc7f16adee5b2986632d3786b56aef2e6c/LICENSE.txt). Use only for evaluation under those terms. |

The official UD Knesset distribution uses CC BY-SA 4.0. The official
Ancient Greek, Latin, and Persian UD editions also carry noncommercial
or share-alike terms. See the [corpus plan](../../docs/multilingual-corpora.md)
for alternative material and further annotation work.

## Projection

Each JSONL row is `[split, source, forms, labels]`. CoNLL-U multiword tokens
become single surface tokens, and empty nodes are omitted. The adapter
preserves the original UTF-8 surface forms and drops sentences that exceed
512 surface tokens or contain forms with embedded whitespace. It maps
dependencies to zero-based surface indices and masks syntax where a
multiword token has multiple external governors. The root head and missing
labels use `-100`. Relation labels use the runtime's coarse inventory.

The adapter aligns each Hebrew BIOSE sentence to its CoNLL-U sentence by
checking the ordered sequence of syntactic word forms. It masks NER when
alignment fails. The supported entity classes are PER, LOC and ORG, with GPE
mapped to LOC. BIOSE boundaries collapse to token classes. A multiword token
keeps its NER label when all constituents agree, and nested labels with
conflicting supported types are masked. PADT has no NER supervision.

The current model format consumes UPOS, coarse dependency relations, heads,
and token-level NER. Use the original snapshots for lemmas, morphology,
document identifiers, and offsets. Published splits are kept as supplied and
this projection does not deduplicate across source documents.

## Fit and verify the Hebrew pilot

Use the [standalone CMake targets](../../docs/arabic-training.md) and export
`CRISPEMBED_ARABIC_NLP=1`. The Arabic-specific CLI and script names remain
for backwards compatibility. The Hebrew GGUF carries a mandatory language tag.

```sh
export PYTHONPATH=tools/arabic_nlp
python tools/arabic_nlp/fit.py he-fit.jsonl hebrew --sizes md --language he
python -c 'from sweep import sweep, Path; sweep(Path("build"), Path("hebrew"), Path("heout"), "he", ["md"])'
python tools/arabic_nlp/eval_ar.py build/eval-crisp-ar he-test.jsonl heout/metrics.json heout/*.gguf --language he
```
