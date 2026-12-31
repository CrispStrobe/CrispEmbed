# Arabic POS with manually tagged dialect words

This experiment tests whether independently annotated dialect text corroborates open-class word-level repairs in Modern Standard Arabic. It compares with the same two-stage selector and decimal and closed-class extension used by the earlier spelling experiment. [Earlier lexical fit](../arabic-lexical-pos/README.md)

## Training and calibration

QCRI provides 350 manually segmented and POS-tagged tweets in each of Egyptian, Gulf, Levantine and Maghrebi Arabic. The publisher releases the dataset under Apache-2.0. The fitter verifies the four source files against SHA-256 digests from the pinned release. It keeps whole sentences together, deduplicates normalized sentences and reserves a deterministic 20% hash bucket for calibration. Only the aggregate learned spelling evidence enters the fit receipt. [Publisher release and terms](https://alt.qcri.org/resources/da_resources/) · [Dataset card and annotations](https://huggingface.co/datasets/QCRI/arabic_pos_dialect) · [Pinned source](https://github.com/qcri/dialectal_arabic_resources/tree/1d5f52c76073599c172b747799eb8722a758c95d)

The projection accepts one content tag per written word, with optional article or nominal inflection tags. It maps V, NOUN, ADJ, ADV and NUM to their corresponding UPOS categories. Forms with other clitics or more than one content tag remain unlabelled. The gate can propose one of the five tags only where the previous model selected one of those categories. The spelling must have at least four QCRI observations for the proposed tag across at least two dialects. Both the modern and literary training replay registers need at least eight labelled examples of the spelling. The smallest of the candidate tag proportions in the three sources provides the reliability score.

Calibration considers one to three additional native votes and reliability floors between 0.80 and 0.98. A setting must improve at least one fold without reducing the others. The folds are two overlap-screened Hindawi development works, the modern replay calibration panel and separately reserved QCRI sentences screened against both training sources. The previous tagger has already seen the modern replay.

## Evaluation

Both treebanks remain evaluation-only. The report includes the earlier replay overlap screen and the replay and QCRI screens combined. It checks native raw spans with the same reference projection as the earlier runs and compares independent Al-Ansari passages and manually reviewed IAHLT POS labels separately.

The split retains 1,106 training sentences and 286 calibration sentences before overlap screening. The fitter retains 65 spellings. None of the configurations corrects a POS label on calibration, so the gate stays inactive. PADT remains at 22,348 of 23,537 and PUD at 16,445 of 20,747. [Fit and overlap counts](fit.json) · [Held-out scores](scores.json)

## Reproduce

Stage the three lexical evidence receipts, allowed replay, prior native model and split checkpoints, and the pinned evaluation archive. The tool fetches the four permitted QCRI files by revision. [Build and input instructions](../arabic-context-prior/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/arabic_dialect_prior.py
seal=$(sha256sum ar.dialect-prior-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_dialect_prior.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
