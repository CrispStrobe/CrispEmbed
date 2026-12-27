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

Use the [standalone CMake targets](../../docs/arabic-training.md) with their default settings.
The Arabic-specific CLI and script names remain
for backwards compatibility. The Hebrew GGUF carries a mandatory language tag.

```sh
export PYTHONPATH=tools/arabic_nlp
python tools/arabic_nlp/fit.py he-fit.jsonl hebrew --sizes md --language he
python -c 'from sweep import sweep, Path; sweep(Path("build"), Path("hebrew"), Path("heout"), "he", ["md"])'
python tools/arabic_nlp/eval_ar.py build/eval-crisp-ar he-test.jsonl heout/metrics.json heout/*.gguf --language he
```

## Reproduce the multilingual run

Run on a CUDA worker from a clean checkout with the pinned ggml submodule. Use a
fresh working directory outside the checkout for each language. Python 3.13,
CUDA PyTorch, gguf 0.17.1 and Stanza 1.11.0 were used for this run.

```sh
root=$PWD
python -m pip install gguf==0.17.1 stanza==1.11.0 requests
python -c 'import stanza; [stanza.download(x, package="default_fast") for x in ("la", "grc", "fa")]'
cmake -S tools/arabic_nlp -B build-lite -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-lite --target crisp-ar test-crisp-ar test-crisp-tree eval-crisp-ar crispembed-quantize crispembed-diff-arabic
ctest --test-dir build-lite --output-on-failure
python -m unittest discover -s tools/nlp
python tools/arabic_nlp/test_v2.py build-lite
work=$(mktemp -d)
for language in he grc la fa; do
    mkdir "$work/$language"
    (cd "$work/$language" && bash "$root/tools/nlp/train_language.sh" "$language" "$root/build-lite")
done
```

For Persian, restore the pinned `fa.inputs/` archive in the Persian working
directory after Tatoeba's weekly export changes. The adapter verifies its
digests even offline. Keep the credits alongside the results. The
[Arabic recipe](../../docs/arabic-training.md) has its own source collection
and split procedure.

The script trains three widths twice. Each trial uses seed 261226, AdamW,
at most ten epochs and patience two. The initial rates are 0.004 and 0.0015
for Hebrew, 0.0025 and 0.0015 otherwise. Only summed development cross entropy
selects a checkpoint. Preserve the selection history, per-size training logs,
source and annotation receipts, and precision report. Quantization compares
all eight combinations of keeping the mixer, labels and arc projections in
F16 for Q8_0 and Q4_0. The encoder must use the requested storage type.
A missing precision fails the grid check.

Set `EVALUATE_UD=1` for the extra test run where permitted by the
[edition terms](ud_sources.json). The only eligible training source in that
manifest is IAHLT. The Latin ITTB, Ancient Greek Perseus, Persian PerDT and
Arabic PADT entries have test files only. The optional audit compares whole
normalized token sequences and scores unseen sentences separately when
overlap occurs. It cannot detect all paraphrases or partial overlaps.

### Training sources and annotation

* Latin uses an [edition allowlist](latin_sources.json) from CLTK's Latin
  Library mirror. It separates authors across splits. Preserve the edition
  and transcription credits in the [receipt](../../docs/validation/nlp/la/la.raw.receipt.json).
* Ancient Greek uses John H. Boyer's CC0 Plato and Aristotle files and the
  CC BY 4.0 MACULA SBLGNT fields. Preserve the [source notices](../../docs/validation/nlp/grc/grc.raw.receipt.json).
  The adapter splits by work or NT book and maps supported morphology to
  coarse POS. Sentences with unsupported labels receive teacher POS there.
* Persian uses the public-domain pesOPV and attributed Tatoeba dialogue
  under [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/).
  See [source hashes and terms](../../docs/validation/nlp/fa/fa.sources.json)
  and [contributor IDs](../../docs/validation/nlp/fa/fa-credits.tsv).
  Look up a sentence at `https://tatoeba.org/en/sentences/show/{sentence_id}`.
  Group Tatoeba links before splitting and reserve complete biblical books.
* Stanza 1.11 supplies POS, lemmas for name lookup, dependency labels and
  governor indices on the permitted raw texts. The
  [Latin](https://huggingface.co/stanfordnlp/stanza-la),
  [Ancient Greek](https://huggingface.co/stanfordnlp/stanza-grc)
  and [Persian](https://huggingface.co/stanfordnlp/stanza-fa) teacher model
  cards list Apache 2.0. Upstream models have their own training histories.
  The external treebank results measure performance against human annotations
  in domains familiar to some teachers. They cannot establish independence
  from teacher training data.
* ARMAN supplies Persian entity labels. Greek and Latin use small seed
  dictionaries with inflectional matches via the teacher lemma. Their
  held-out entity F1 measures reproduction of incomplete weak labels.
  Unlisted names can be missed and homographs can be mislabeled. Hebrew
  uses the aligned IAHLT labels. A token-level label cannot establish exact
  multiword entity boundaries.

### Checking a complete set of files

Collect the 60 v2 GGUF files in one directory, or use symlinks. The test
workers used a separate shared library linked from the position-independent
standalone target and a full desktop build with default NLP settings.
The paths below are relative to the repository root.

```sh
python tools/nlp/check_models.py build-lite/crisp-ar "$models" complete.json --full build-ar
PYTHONPATH=python python tools/nlp/check_bindings.py "$lib" "$models" build-lite/crisp-ar
python tools/arabic_nlp/check_server.py build-ar --v2
```

The last command checks all twelve Arabic registry aliases with an empty
cache, then with offline access, and exercises the legacy route. For the
Rust test, put `check_nlp.rs` in `crispembed/examples/`, point
`CRISPEMBED_SYS_LIB_DIR` at the directory containing the enabled library,
and run `cargo run -p crispembed --features arabic --example check_nlp -- "$models"`.
For Dart, put `check_nlp.dart` in the Dart package root and run
`dart run check_nlp.dart "$lib" "$models"` there. Use absolute paths.

After collecting the results into `docs/validation/nlp/`, run
`python tools/nlp/report.py`. It checks filenames, hashes, tensor
thresholds and test denominators before regenerating the table.

See [experimental sentence taggers](V3.md) for v3 training, native evaluation and precision checks.

## Cross-corpus evaluation

The [additional UD manifest](transfer_sources.json) contains only test files. It lists exact revisions, upstream credits, licences and Git blob identifiers. The training reader cannot select these sources. The [transfer report](../../docs/validation/nlp/transfer/README.md) includes the evaluation commands, coverage limits, overlap screening, native clitic spans and paired Greek experiments.
