# Arabic POS with natural noun–verb contexts and inflected forms

The earlier ChainBank headword repair supplied three additional correct PUD tags. This comparison tests a contextual selector trained on natural modern sentences and a separate repair using generated inflection evidence. Both start from that verified selector. [Earlier benchmark](../arabic-contrast-pos/README.md)

## Contextual supervision

The model-assisted Arabic review labels 189 training targets and 68 development targets. Two training targets are left unresolved. Every scored target aligns to its original UTF-8 byte range. The labels use Arabic text alone and have yet to receive independent human review. The development contributors are disjoint from training contributors. [Original passages and credits](../arabic-tatoeba-review/README.md) · [Target labels](labels.json)

The context fit adds a regularized correction to the released noun–verb logit difference. Its features are the native tags immediately before and after the token, with sentence boundaries kept separate. The fit uses the 151 training targets for which the preceding selector proposes NOUN or VERB. A repair can change between those two labels only when the target appears in the released top three.

On the contributor-disjoint development sample the preceding selector agrees with 49 of 68 provisional labels and assigns X to three of the other targets. The released Q8 top three contains the reference for all 68 targets. The fitted context rule produces no supported change there. These counts measure a ranking problem on this selected and model-assisted sample. A broader modern panel with independent POS review is needed to estimate accuracy.

## Inflected ChainBank evidence

The separate inflection repair uses the published CrispFolio table derived from Arabic ChainBank 1.3 and probability-free CAMeL Morph MSA 1.0. It uses generated past, present and imperative forms, plus nominal plurals whose lexical class is unambiguous in the pointed source headword. It rejects unresolved and conflicting classes. The importer finds 41,070 bare generated keys and retains 26,099 singleton classes absent from the existing bare headword table. [CrispFolio inventory and terms](https://github.com/CrispStrobe/CrispFolio/blob/210911d3a6613029ae127b33e7fdb3aa6cccc62a/docs/ARABIC-LEXICAL-SOURCES.md#generated-forms) · [Pinned inflection table](https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/f6386aedea224dd6841c7654f9348eeb32c6523b/lexical/v2/arabic-chainbank-v1.3/forms.tsv) · [CC BY 4.0 notice](https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/f6386aedea224dd6841c7654f9348eeb32c6523b/lexical/v2/arabic-chainbank-v1.3/forms-ATTRIBUTION.txt)

The repair can change X only when the released top three includes the lexical tag and another native prediction supports it. The selected minimum confidence is 0.85 with one native vote. It gains four tags across the two literary development works and the modern replay. The contextual path finds no threshold with a calibration gain and abstains. [Sealed fit](fit.json)

## Held-out results

| Supplied-token or exact-span POS panel | Earlier selector | Sealed selector |
| --- | ---: | ---: |
| PADT, supplied tokens | 22,348 / 23,537 | 22,348 / 23,537 |
| PUD, supplied tokens | 16,448 / 20,747 | 16,448 / 20,747 |
| Al-Ansari classical, exact spans | 2,484 / 3,380 | 2,485 / 3,380 |
| Al-Ansari modern, exact spans | 3,297 / 4,006 | 3,297 / 4,006 |
| Reviewed IAHLT, overlap screened | 1,674 / 2,529 | 1,674 / 2,529 |

Both raw treebank results and both overlap-screened supplied-token results tie the prior selector. The classical passage gain is one correct label, with a paired interval that includes zero. Three native tests passed on Colab CPU. [Paired scores](scores.json)

## Reproduce

Restore the artifacts from the earlier ChainBank exercise and the original evaluation ZIP. Place the verified inflections at `chainbank-forms.tsv` and the headword CSV at `ar.chainbank.csv`. The loader checks both digests. [Earlier inputs and build commands](../arabic-contrast-pos/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/arabic_natural_pos.py
seal=$(sha256sum ar.natural-pos-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_natural_pos.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
