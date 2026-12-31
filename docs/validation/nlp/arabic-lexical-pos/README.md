# Arabic POS with decimal and closed-class evidence

This comparison holds the existing two-stage selector fixed and learns an additional source of POS evidence from the permitted replay. There are two types of candidate, exact decimal tokens and Arabic spellings with consistent closed-class labels in both registers. Both are evaluated against the earlier selector on PADT and PUD. [Earlier benchmark](../arabic-dual-pos/README.md)

## Held-out results

| POS panel | Earlier selector | With lexical and decimal evidence | Net correct tags |
| --- | ---: | ---: | ---: |
| PADT | 22,346 / 23,537 | 22,348 / 23,537 | +2 |
| PUD | 16,445 / 20,747 | 16,445 / 20,747 | 0 |
| Al-Ansari classical | 2,484 / 3,380 | 2,484 / 3,380 | 0 |
| Al-Ansari modern | 3,290 / 4,006 | 3,296 / 4,006 | +6 |
| Reviewed IAHLT, overlap screened | 1,673 / 2,529 | 1,673 / 2,529 | 0 |

The repair raises full and overlap-screened PADT accuracy by two tags. PADT raw span-and-tag F1 rises from 94.907% to 94.915%. PUD has zero net change in all three views. The 95% PADT paired interval for the supplied-token change is 0.000 to +0.022 percentage points. All three native checks passed on Colab CPU. [Sealed fit](fit.json) · [Held-out scores](scores.json) · [Learned entries](evidence.json)

## Training and calibration

The counts use only the replay's training partition. Modern IAHLT text and literary works have separate counts. For each shape or spelling, both registers must nominate the same most frequent tag. A tie in either register makes the entry ineligible. The reliability is the smaller observed proportion. The original source annotations are teacher-derived. The number of examples in each register must reach eight for decimals and 20 for lexical evidence. The fit counts 336,941 literary and 607,919 modern tokens and retains 167 lexical entries and one decimal shape.

Whole decimal tokens contain Unicode decimal digits with at most one internal separator from period, comma, Arabic decimal separator or Arabic thousands separator. Integers and tokens with an internal separator have separate counts. The only possible tag from these entries is NUM. Mixed letters, signs and ranges do not qualify. Arabic spelling counts fold the ordinary vowel marks and retain the other letters. The eligible tags are ADP, AUX, CCONJ, DET, PART, PRON and SCONJ. This selector leaves the native token positions and byte spans intact.

The counts exclude the exact normalized sentences of a deterministic modern calibration sample. The release tagger has already seen that replay material. Two separate Hindawi development works supply the literary calibration. Each rule is evaluated on up to 800 whole sentences per fold, selected by hash from sentences with an eligible spelling. The same candidate must have nonnegative net change on all three folds and positive change on at least one. The fit selects the largest worst-fold gain, then the combined gain, fewer losses and the stricter thresholds. A candidate family with no qualifying setting abstains.

A proposed repair preserves edits made by the two-stage selector and existing PROPN, PUNCT and SYM tags. The lexical repair also preserves X and requires support from another native predictor. A whole decimal can change X to NUM when its learned gate qualifies. Calibration chooses the reliability floor and minimum native votes for each family. Exact settings and source hashes are sealed before scoring either treebank.

Calibration selects a 90% reliability floor for both candidate families. The lexical gate requires two native votes. The word-shape gate can apply its NUM proposal from the register counts alone.

## Evaluation

PADT and PUD reuse the earlier supplied-token projection and raw span-and-tag check. A simultaneous gain requires positive change over the earlier two-stage selector on both full and overlap-screened supplied-token sets. The evaluation verifies the earlier scores and raw F1 counts before comparing. Independently annotated Al-Ansari and reviewed IAHLT morphology labels serve as transfer checks. They enter only evaluation. [Projection for the reviewed IAHLT source](../arabic-name-candidates/README.md#sources-and-splits)

## Reproduce

Use the released Q8 at `baseline/ar.gguf`, the pinned `ar.soft.jsonl`, and the two reproduced `ar.refresh.pt` and `ar.affix.pt` checkpoints. Keep the original `arabic-audit.zip`. [Checkpoint input documentation](../arabic-dual-pos/README.md#reproduce) · [Al-Ansari archive](https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pip install gguf==0.17.1 scipy
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'
python tools/nlp/arabic_lexical_pos.py
seal=$(sha256sum ar.lexical-pos-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_lexical_pos.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
