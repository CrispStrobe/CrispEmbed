# Arabic name candidates from MASSIVE

MASSIVE supplies localized Saudi Arabic assistant commands with typed slots. This trial tests whether those contexts improve `PROPN` proposals from the released Arabic GGML model. The slots identify names or places according to the command task. They are proxy labels for candidate generation. Amazon released MASSIVE under CC BY 4.0 and credits the underlying SLURP English text under CC BY 4.0. [Publisher release](https://www.amazon.science/blog/amazon-releases-51-language-dataset-for-language-understanding) · [Attribution notice](https://github.com/alexa/massive/blob/f966f21846043aabef9b0f974fa7970027f43738/NOTICE.md) · [Pinned Arabic files](https://huggingface.co/datasets/AmazonScience/massive/tree/ed58ac423a2f4121720918bf5301577edce4ffd3/ar-SA)

The intake requires exact reconstruction of the utterance and a slot aligned to a complete written token. It uses single-word `person`, `place_name` and `artist_name` values, screens generic terms and masks ambiguous attached forms when a shorter name is present. A training spelling needs at least two distinct templates after removing slot values. Exact and five-word overlaps with the existing POS replay and IAHLT fit and validation rows are excluded. The intake leaves words outside the positive slots unlabelled.

The matched arms fit the existing logistic classifier with the same native Q8 POS logits, entity-head margins and IAHLT spelling features. Each arm adds the same number of positive examples to the unchanged IAHLT sample. The control resamples IAHLT positives while the other arm takes them from MASSIVE. Both use the same IAHLT validation panel to choose 75% and 90% minimum entity precision thresholds. The 75% threshold proposes `PROPN` as a candidate. A separate written POS gate requires a witnessed MASSIVE spelling, a positive gain on the calibration pool and nonnegative net change on each of the two literary folds and the modern replay fold.

The fit seals both arms before the held-out comparison. PADT, PUD and reviewed IAHLT morphology stay evaluation-only. The report measures available reference tags beyond the archived IAHLT proposal set, written POS changes under the stricter gate, and raw literal clitic span and tag F1. The archived catalog candidates are a separate comparison. The MASSIVE validation and test gates report positive detection on unseen templates, since entries outside reviewed name slots lack POS labels.

## Results

The source screen reduces 11,514 training utterances to 854 sentences with 879 positive slots across 128 spellings. The native model supplies 857 eligible positive examples from those slots. Each arm adds 857 positives to the matched IAHLT fit. The actual UPOS probes remain subject to the separate cross-register gate. [Sealed fit](fit.json)

| Panel | Archived IAHLT candidate ceiling | Added by resampling IAHLT | Added by MASSIVE | Written POS after gating |
| --- | ---: | ---: | ---: | ---: |
| PADT | 23,438 / 23,537 | 0 | 1 | 22,310 / 23,537 |
| PUD | 18,867 / 20,747 | 1 | 27 | 16,430 / 20,747 |

MASSIVE raises the PUD candidate ceiling to 18,894 of 20,747 (91.07%), leaving 816 reference matches to reach 95%. The overlap screen retains all 27 added PUD candidates across 20,485 scored words. On reviewed IAHLT morphology both arms supply 32 correct name candidates beyond the released tag choice. Every written override threshold loses tags on the modern replay. At the 0.975 cutoff each arm loses 19 there, so both gates abstain. Written POS ties the released Q8 at 94.79% on PADT and 79.19% on PUD. Literal span and tag F1 also ties at 92.80% and 74.27%. [Held-out scores and overlap screens](scores.json)

The held-out IAHLT entity test finds 454 correct name tokens out of 609 proposals with MASSIVE and 452 out of 605 with the control. On template-disjoint MASSIVE test utterances, detection rises from 181 to 184 of 237 eligible positive slots. Those figures measure entity proxies. [Held-out scores](scores.json)

Kaggle CPU passed the Arabic contract, classical and dependency tree tests. The evaluator was compiled from CrispEmbed `08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6` with the native activation diagnostic from PR #472 and ggml `1954f130d2ba20a40cd026b321edb61603b67906`.

## Reproduce

Restore the pinned Arabic Q8 at `baseline/ar.gguf` and the permissive replay at `ar.soft.jsonl`. Stage the pinned PADT and PUD test files in `data`. The fitter verifies the MASSIVE and IAHLT checksums. The contextual Arabic comparison and IAHLT files can be staged in advance for an offline worker. [Earlier name fit and source pins](../arabic-name-candidates/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install gguf==0.17.1 scipy pyarrow torch
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'

origin=https://huggingface.co/datasets/AmazonScience/massive/resolve/ed58ac423a2f4121720918bf5301577edce4ffd3/ar-SA
for part in train validation test; do
    curl -fsSL --retry 3 "$origin/$part/0000.parquet" -o "massive-$part.parquet"
done
python tools/nlp/arabic_massive_names.py
seal=$(sha256sum ar.massive-fit.json | cut -d ' ' -f 1)
python tools/nlp/arabic_massive_names.py --evaluate-seal "$seal"
```
