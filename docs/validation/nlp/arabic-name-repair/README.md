# Arabic POS with guarded proper-name evidence

The earlier broad name override gains 915 correct PUD tags and loses 1,197 PADT tags. This experiment evaluates a narrower rule on top of the decimal and closed-class selector. A proposal can change a common noun or adjective to PROPN. It preserves unknown tags and decisions changed by an earlier stage. [Earlier entity experiments](../arabic-name-candidates/README.md) · [Decimal and closed-class selector](../arabic-lexical-pos/README.md)

## Training and calibration

The experiment uses the earlier name model trained on the cleaned Arabic IAHLT Named Entities train split under CC BY 4.0. It rebuilds and checks the spelling counts from that split, with the same five manually reviewed POS evaluation articles excluded. A proposed name must appear as a person or place in at least two training documents and have at least 90% positive document counts. It also needs PROPN in the native top three, or four positive documents and zero negative documents.

The validation set excludes documents and shared passages from name training. The entity metric uses the person and place spans as a proxy for names. It includes a separate POS check on up to 720 hash-ranked sentences each from two Hindawi development works and the modern replay calibration panel. A cutoff must reach at least 95% entity precision over at least three eligible proposals and preserve the POS accuracy of each calibration fold.

At 0.95 the rule correctly recognizes four entity tokens out of four proposals. It breaks two formerly correct POS tags in the modern replay panel and corrects none. All five thresholds lose POS accuracy in that panel. The sealed fit therefore abstains. [Calibration fit](fit.json)

## Evaluation

PADT, PUD, the Al-Ansari passage archive and the separate IAHLT morphology review serve only as evaluation. The report retains supplied-token results with and without the previous replay overlap, as well as native raw span-and-tag F1. See the [earlier name study](../arabic-name-candidates/README.md#sources-and-splits) for source and projection details.

With the gate inactive, PADT matches the decimal and closed-class selector at 22,348 of 23,537 and PUD matches it at 16,445 of 20,747. The raw-span and independent passage results also match. All three native checks passed on Colab CPU. [Held-out scores](scores.json)

## Reproduce

Stage the earlier three lexical receipts, the verified GGUF at `baseline/ar.gguf`, the allowable replay, the archived splitter checkpoints and the pinned Al-Ansari ZIP. Use a Release build of the standalone native evaluator and its three focused contract tests. [Earlier inputs and build commands](../arabic-context-prior/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/arabic_name_repair.py
seal=$(sha256sum ar.name-repair-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_name_repair.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
