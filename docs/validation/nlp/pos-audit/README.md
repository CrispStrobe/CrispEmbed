# What would get CrispEmbed past 95% POS?

## Controlled comparisons

We reran all 5,673 pinned test sentences on Colab. The native counts and hits match the recorded medium Q8_0 scores exactly. No test sentences entered training. All columns below score the same original surface tokens per row, including punctuation. The final column excludes punctuation for the strongest reference. The reference models run in Stanza 1.11.0. They are evaluation comparators, and several have seen training splits of the corresponding treebanks.

| Test | Scored tokens | [Native](native.json) | [Stanza on surface forms](teacher.json) | [Predicted splits and syntax](segmented.json) | [Greek BERT](greek.json) | Reference without punctuation |
|---|---:|---:|---:|---:|---:|---:|
| Arabic PADT | 23,537 | 67.47% | 85.95% | 95.48% | — | 95.06% |
| Hebrew Knesset | 1,844 | 87.42% | 84.11% | 97.40% | — | 96.96% |
| Persian PerDT | 23,770 | 91.13% | 96.90% | 97.14% | — | 96.86% |
| Latin ITTB | 29,839 | 92.55% | 98.85% | — | — | 98.66% |
| Ancient Greek Perseus | 20,924 | 83.12% | 92.02% | — | 93.86% | 93.10% |

The [projection](../../../../tools/nlp/prepare_ud.py) represents a multiword token by its one component governed from outside the group or by the root. Ambiguous groups and unsupported tags are masked. The reference predicts expansions and dependencies, then uses those **predictions** to identify the representative word. No sentence required the alignment fallback. It gets the original sentence boundaries and space-separated surface forms. It does not measure raw document segmentation. The separate `gold_words` diagnostic in teacher.json supplies gold splits and uses a different denominator. It is excluded from the table.

Arabic has 3,200 scored multiword tokens. With the same POS weights their accuracy rises from 22.50% to 95.19% with expansion and projection. Single-word accuracy moves from 95.94% to 95.53%. Hebrew has 488 scored multiword tokens and moves from 44.67% to 96.11% on those. The full pipeline changes tokenization, context and projection together. This experiment does not isolate a single component.

## Proposed acceptance sequence

1. **Fix training targets before increasing model width.** The current [annotation](../../../../tools/nlp/annotate.py) and [Arabic teacher](../../../../tools/arabic_nlp/corpus.py) bypass multiword expansion. Keep immutable byte offsets and an internal list of grammatical words. Predict splits and project labels consistently. Give unsupported and ambiguous forms a missing label. Audit `X` before using it as a target. Arabic has 2,817 NOUN→X and 606 VERB→X native errors.
2. **Train a sentence-context POS model.** The current [encoder](../../../../tools/arabic_nlp/fit.py) sums ten hashed features and mixes a three-token window. Test a character encoder and two bidirectional recurrent layers or a small transformer, with a POS-only loss first. Distill high-confidence soft labels on cleared inputs. Compare morphology features, expansion, and auxiliary tasks separately on development sets. Require independent human judgments on ambiguous cases. Add the winning graph to ggml and repeat tensor and decoded parity checks.
3. **Target the persistent errors.** Greek needs reviewed particle, adverb and conjunction distinctions. Native ADV→CCONJ accounts for 653 errors. Use a second independent annotator and adjudicate disagreements. Persian has 651 PROPN→NOUN errors. Expand named-person and place coverage. Latin has 426 NOUN→VERB errors. Include inflectional candidates and disambiguate from context.
4. **Freeze the quality gate.** Require at least 95% per language on untouched adjudicated documents with vocabulary and genre breakdowns. Report per-work scores and uncertainty, punctuation-free scores, all 17 UD POS categories including INTJ, coverage, and end-to-end span-plus-POS F1 separately. Keep today's masked 16-class score for continuity. Hold out entire works and parallel editions before labeling. The current Hebrew evaluation is particularly small. No result here establishes performance on classical Arabic, medieval Hebrew or philosophical Greek.
5. **Compress last.** Medium F32 differs from medium Q8_0 by at most 0.06 percentage points in POS. Larger F32 clears 95% in zero languages. Recheck the new model after quantization on the frozen evaluations.

## Source changes since the original run

Reviewed [CrispEmbed ab6fb1415](https://github.com/CrispStrobe/CrispEmbed/tree/ab6fb1415a11dd239754bb7c7f639c5083604c95), [CrispFolio f67a52c](https://github.com/CrispStrobe/CrispFolio/tree/f67a52ca8018a3bf5aab039b78906984dcd1499d) and [the published snapshot](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/e5fb8b807f6e71cbb75c7d49a0fa269c519cb131). The new rabbinic Hebrew model and Van Dyck evaluation measure vowel restoration. CrispFolio has added commentary and pointed collections and consolidated duplicate works. Use work identities for splitting and preserve edition provenance.

* [Arabic](https://huggingface.co/datasets/cstr/crispfolio-sources/commit/ab2c03216f96615acc16150e593a8d116752d06b) has 122 Hindawi books plus Galen, 6,610,911 Arabic words by the audit counts, excluding the duplicate TEI representation. Include philosophy and theology alongside modern prose. The [vocalized additions](https://huggingface.co/datasets/cstr/crispfolio-sources/commit/7c7a425211a002ef1ff812ac5ab0020b8849abab) include al-Māwardī and seven hadith collections. Deduplicate against the existing hadith sets and reserve existing test passages.
* [Hebrew and Aramaic](https://huggingface.co/datasets/cstr/crispfolio-sources/commit/d6232609a56ded6c0cbaddf73841af6da04ab24b) have 14 additional editions with 1,139,904 Hebrew-script words. Separate Aramaic and keep an independent historical Hebrew test.
* [openMGH and Salamanca](https://huggingface.co/datasets/cstr/crispfolio-sources/commit/e5fb8b807f6e71cbb75c7d49a0fa269c519cb131) add scholarly TEI. Filter by language and remove editorial apparatus. Verify each edition's terms before training. The new texts provide context, not adjudicated POS tags. No comparable new gold Greek or Persian labels were identified in this review.

## Replay on a remote worker

Use the [same test manifest](../../../../tools/nlp/ud_sources.json), native build and model files as the original run. Install Stanza 1.11.0 and cache the named processor packages in the JSON receipts via `stanza.download` with `package=None`. Verify the [POS weight hashes](pos.sha256) for the selected packages. The Greek transformer used [Ancient Greek BERT](https://huggingface.co/pranaydeeps/Ancient-Greek-BERT/tree/5e3e29ece1d63029baa226f11105b1e8277c4f07). No weights or test text are included here.

```sh
for source in padt iahlt-knesset ittb perseus perdt; do
  python tools/nlp/fetch_ud.py "$source" data
done
python tools/nlp/pos_audit.py data native.json --native build/eval-crisp-ar --models models
python tools/nlp/pos_audit.py data teacher.json
python tools/nlp/pos_segment.py data segmented.json
python tools/nlp/pos_greek.py data greek.json
```
