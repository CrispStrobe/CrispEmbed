# Arabic POS gains on PADT and PUD together

The earlier Arabic splitter chooser improved supplied-token POS on both PADT and PUD. The later proper-name override improved PUD and regressed substantially on PADT. This comparison checks the same selector on both treebanks under their original label conventions. [Splitter chooser](../arabic-split-choice/README.md) · [Proper-name override](../arabic-name-candidates/README.md)

## Held-out results

| Panel | Scored tags | Released Q8 correct | Earlier chooser correct | Two-stage selector correct |
| --- | ---: | ---: | ---: | ---: |
| PADT | 23,537 | 22,310 | 22,343 | 22,346 |
| PUD | 20,747 | 16,430 | 16,443 | 16,445 |

The same selector gains 36 correct PADT tags and 15 correct PUD tags, reaching 94.94% and 79.26% respectively. The residual adds three PADT tags and two PUD tags over the earlier splitter chooser. Both scores remain below 95%.

After overlap screening, PADT gains 37 tags on 23,046 scored tokens and PUD gains 15 on 20,485. The full-panel paired 95% interval is +0.053 to +0.254 percentage points on PADT and −0.005 to +0.154 on PUD. Raw span-and-tag F1 rises from 94.75% to 94.91% on PADT and from 62.23% to 62.29% on PUD. [Fit and threshold](fit.json) · [Paired scores](scores.json)

The selector gains 66 correct tags on the 27,734 screened, reserved Hindawi tokens. It gains six tags each on Al-Ansari classical and modern passages and scores the same 1,673 of 2,529 reviewed IAHLT tags as the released model. The candidate remains experimental.

The Colab T4 worker reproduced the two archived splitter checkpoints and both Q8 files byte for byte. It used CrispEmbed `22f8725a3951f917f371f81f5fff109f89f2bde7` and ggml `1954f130d2ba20a40cd026b321edb61603b67906`. The contract, dependency-tree and classical-ranking checks passed. [Splitter rebuild receipt](split-rebuild.json)

## Selector

The first stage is the earlier chooser over the released, ordinary-dropout and affix-dropout splitters. The native GGUF variants share 42 byte-identical nonsplitter tensors with the released model. The replay verifies both splitter and whole-file digests. The script can recalibrate the original chooser on its prescribed development works if regenerating the splitters yields different files.

The second stage tries the frozen logit selector only on words where the first stage left the released tag in place. A proposed change needs agreement from at least one native alternative. This stage preserves X, PROPN, PUNCT and SYM in both directions. The first stage can still make its original choices on those tags. All candidates share the same supplied token positions or exact raw spans. [Logit selector](../arabic-pos-evidence/README.md)

The residual cutoff is selected before the external test files are fetched. The calibration uses the original two overlap-screened Hindawi development works and a deterministic sample of the permitted IAHLT teacher-labelled training replay. The modern sample has already been seen by the parent tagger, so its counts calibrate the gate and do not estimate transfer. A cutoff must have nonnegative net change against the historical chooser on all three sets and a positive change on at least one. Selection maximizes the smallest gain, then the combined gain, then the cutoff. The selector falls back to the historical chooser if the residual fails this criterion.

Calibration selects a cutoff of 0.20. The residual adds two correct tags on the first Hindawi work and has zero net change on the second work and on the modern replay sample.

## Evaluation

PADT and PUD use the pinned supplied-token projection and raw byte-span F1. The simultaneous-gain check requires an increase against the released model in both full and overlap-screened supplied-token panels. The report also measures against the historical chooser and records the strict split pass as a fixed control. Reserved Hindawi, independent Al-Ansari and agreed labels from the separately licensed IAHLT morphology test are cross-checks. The IAHLT morphology labels stay outside fitting and threshold selection. Its scores exclude detected text overlap with the permitted replay. Intervals use sentence or passage resampling and the shared span rule where applicable. [IAHLT source and agreed-label projection](../arabic-name-candidates/README.md#sources-and-splits)

## Reproduce

Use the hashes and source inputs from the previous splitter experiment. Retain the released Q8 at `baseline/ar.gguf` and the pinned Al-Ansari archive as `arabic-audit.zip`. Rebuild or restore the two verified splitter checkpoints before calibrating the composite selector. [Splitter inputs](../arabic-split-choice/README.md#reproduce) · [Al-Ansari archive](https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pip install gguf==0.17.1 scipy
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'
python tools/nlp/refresh_split.py ar
python tools/nlp/arabic_dual_pos.py
seal=$(sha256sum ar.dual-pos-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_dual_pos.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
