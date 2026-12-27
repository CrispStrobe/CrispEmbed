# Project Ben-Yehuda classics for Hebrew POS training

The CrispFolio manifest lists 400 groups covering 1,281 works and about 9.4 million words. It identifies public-domain editions, authors, translators and source paths. The extractor reads the manifests from one immutable CrispFolio commit and validates their SHA-256 digests. It reads texts from the pinned public-domain dump, strips a UTF-8 BOM from each part and checks the length and digest of each group in manifest order before using any part. Credit the **Project Ben-Yehuda volunteers** and retain the authors, translators, editions and original source URLs with the data. [Classics manifest](https://github.com/CrispStrobe/CrispFolio/blob/5de06b0d0f047ec4e0e5f19e2323e82b68532d78/tool/ben_yehuda_classics.json) · [Project Ben-Yehuda](https://benyehuda.org) · [Rights index](https://github.com/HeOCR/htext/tree/dfd22d675b41a2f69730606c99980ed32d5d830b)

Every emitted row belongs to `train`. The extractor reserves Lilienblum and PBY 661, looks for the known Hebrew holdout authors and work titles, and excludes any group containing a work ID from the earlier pointed or unpointed catalogs. It screens exact normalized rows and shared six-word sequences against the full PBY 661 review witness, the fixed Hebrew precision panel, the prior v3 Hebrew raw rows and the IAHLT Knesset test projection. Supply any additional screened or adjudicated Hebrew panels and prior training files as `--exclude SHA256=PATH` arguments. The reader accepts JSONL rows with a surface-token array in column three or a `words` field. [Independent review protocol](https://github.com/CrispStrobe/CrispFolio/blob/5de06b0d0f047ec4e0e5f19e2323e82b68532d78/docs/nlp-review-panels.md#keep-the-hebrew-panel-separate) · [Hebrew v3 raw receipt](v3/he.sources.json) · [Knesset test receipt](he/he-eval.jsonl.receipt.json)

Overlap detection folds pointing, case, punctuation and formatting for comparison and preserves the visible Hebrew spelling and pointing in the emitted tokens. Different spellings, shorter partial quotations and embedded Aramaic can survive screening. Keep these records as unlabelled training input and reserve the historical review panel for blind annotation. Review related editions and quotations when extending the evaluation inventory.

## Hosted extraction and teacher labels

Use Python 3.10+ and the standard library for extraction. Place copies of the v3 `he.raw` and `iahlt-knesset.jsonl` named in the receipts under `baseline/`. The command verifies both files. Existing v3 preparation can regenerate them on a hosted worker. [v3 source preparation](../../../tools/nlp/V3.md)

```sh
python tools/nlp/test_hebrew_classics.py
python tools/nlp/hebrew_classics.py \
  --hq-raw baseline/he.raw \
  --knesset baseline/iahlt-knesset.jsonl \
  --out classics/he.raw
```

Add `--max-works 2` for a smoke run in a fresh output directory. With `--dump` the extractor reads the `txt/` directory of a local copy of the pinned Project Ben-Yehuda dump and applies the same work checks. Keep `classics/he.sources.json` alongside `classics/he.raw`. Each raw row is `["train", "pby-classics/<original PBY ID>", [surface_tokens], null]`. The receipt binds the row file to its SHA-256 digest and records the source groups, original part IDs, part digests, exclusions and counts.

With the Hebrew Stanza 1.11 processors from the v3 recipe installed, generate silver labels on a hosted worker. Retain the source and teacher receipts together.

```sh
python tools/nlp/expand_train.py he --data classics --components \
  --out classics/he.components.jsonl
```

Add only the resulting training rows to a separate experiment that uses the existing development and test sets for their respective purposes. The extraction and teacher steps produce no model or new accuracy result.

## Controlled training runs

The [replay experiment](replay/README.md) uses the same development split in three runs. One keeps the previous training rows, one adds Aaron Bernstein’s science books, and one adds historical scholarship. The latter includes Fabius Mieses on philosophy, Solomon Rubin on Spinoza, Israel Chaim Tawiow on the Bible and Talmud, Jonas Julius Wiesner on the Jerusalem Talmud, Yehoshua Mezah on faith and enlightenment, and Ze’ev Yavetz on scripture and aggadah. All texts come from the Project Ben-Yehuda volunteers. Retain the [science credits](replay/science.sources.json) and [scholarship credits](replay/thought.sources.json).

Use repeated `--work` options for a named set. Selection follows manifest order and rejects unknown, duplicate or excluded IDs. The [complete replay](../../../tools/nlp/run_replay.sh) additionally screens against the previous Hebrew expansion rows with a pinned digest. For just the scholarship texts, run

```sh
python tools/nlp/hebrew_classics.py --hq-raw he.raw --knesset iahlt-knesset.jsonl \
  --exclude 4fd0b4129722b873182db979cd1e339eb2852c2ae2e57f0498c6b024d564b33e=he.soft.jsonl \
  --out thought/he.raw --work pby-16404 --work pby-15100 --work pby-17467 \
  --work pby-46106 --work pby-31623 --work pby-52900 --work pby-50385
```
