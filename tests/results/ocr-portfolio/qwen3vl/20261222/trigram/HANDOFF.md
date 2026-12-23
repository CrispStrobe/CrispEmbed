# Qwen3-VL 2B Q8_0: trigram ban 3 against 0

22 December 2026. This covers only the published Qwen3-VL-2B-Instruct Q8_0 file. Pages, metrics and the decision rule were committed in
`5f2bd4660` before the run ([protocol.json](protocol.json)). Earlier files are unchanged.

## Result

**Keep the default ban of 3 for now. A ban of 0 is better on receipts, invoices and the ruled table, but it fails on pages with dot leaders.**

1. On the two pages with dot leaders ("Preface . . . . v"), ban 0 prints dots until the guard stops it. Everything after the first
   leader is lost.
2. On the other 13 pages, ban 0 is better on 11 and identical on 2. Every run there ends with EOS.
3. The default ban does real damage on receipts: it invents plausible wrong amounts. It is also not safe on leaders, where one page ran to the
   2,048-token cap.

This replaces the recommendation in [defaults/HANDOFF.md](../defaults/HANDOFF.md) to turn the ban off by default for Q8_0. The A/B it asked for found the
leader failure.

## Pairs

Only the ban differs within a pair. Values are ban 3 / ban 0. CER ignores dot leaders, because the labels omit them. Amounts must match
including separators. Numbers are digit groups.

| Page | CER | Amounts correct | Numbers correct | Tokens | Stop |
| --- | --- | --- | --- | --- | --- |
| **Holdouts** | | | | | |
| receipt_historical | 0.0807 / 0.0326 | 5 / 23 of 37 | 67 / 87 of 90 | 461 / 469 | EOS / EOS |
| CORD receipt 33 | partial label | 3 / 8 of 8 | 18 / 24 of 24 | 125 / 114 | EOS / EOS |
| CORD receipt 41 | partial label | 2 / 13 of 13 | 9 / 27 of 27 | 183 / 187 | EOS / EOS |
| CORD receipt 61 | partial label | 1 / 4 of 13 | 20 / 35 of 42 | 183 / 191 | EOS / EOS |
| invoice_grid (authored, synthetic) | 0.0278 / 0.0000 | 6 / 9 of 9 | 21 / 25 of 25 | 128 / 134 | EOS / EOS |
| **tableau-france-2, leaders** | 0.1915 / **0.9240** | not used | 21 / **2** of 44 | 468 / 239 | EOS / **guard** |
| **cakchiquels-13, leaders** | 2.0087 / 0.9720 | none | 20 / **0** of 20 | 2,048 / 207 | **cap** / **guard** |
| **Existing pages** | | | | | |
| receipt | 0.0221 / 0.0000 | 5 / 10 of 10 | 39 / 40 of 40 | 212 / 203 | EOS / EOS |
| table | 0.1072 / 0.0000 | 6 / 15 of 15 | 36 / 51 of 51 | 214 / 245 | EOS / EOS |
| economic-67 | 0.0808 / 0.0188 | none | 37 / 43 of 44 | 585 / 594 | EOS / EOS |
| kafka-211 | 0.0140 / 0.0070 | none | 1 / 1 of 1 | 341 / 341 | EOS / EOS |
| de_prose | 0.0086 / 0.0025 | 1 / 1 of 1 | 4 / 4 of 4 | 219 / 220 | EOS / EOS |
| simple_form | 0.4049 / 0.3968 | none | 3 / 2 of 3 | 59 / 57 | EOS / EOS |
| en_prose | 0.0000, identical | 1 of 1 | 7 of 7 | 158 | EOS |
| freiligrath-46 | 0.0742, identical | none | 1 of 1 | 164 | EOS |

- **Rule outcome: keep 3.** Failed conditions: a page that ends by guard only with ban 0 (tableau-france-2), fewer correct numbers (both leader pages
  and simple_form), and worse CER (tableau-france-2).
- The simple_form failure is an accident of the metric: with ban 3 the missing "1" is supplied by an invented line `code1`. The rule was not
  changed, and the leader pages fail it anyway.
- Calculated afterwards, not part of the rule: over the 13 pages without leaders, correct amounts rise from 30 to 84 of 107, and correct numbers from 263
  to 347 of 359.

### What the errors look like

- CORD 41, ban 3: 30303.00 → 30302.01, 31031.02 and 320321.11; subtotal 316017.00 → 3316017.13; total 365000.00 → 365001.60. With ban 0
  all 13 amounts are right.
- receipt_historical, ban 3: total 39.99 → 39.95, cash 40.00 → 40.08. Ban 0 gets both right. Most of its other amount misses are a dropped
  leading point (.60 → 60).
- CORD 61: ban 0 writes 6.500 for the printed 6,500, which the strict amount count rejects.
- cakchiquels-13, ban 3: the contents come first, with every page number right, followed by about 7,000 characters of invented numbers and blanks. CER on this
  page is inflated further because the model writes the small capitals as capitals.

## Checks

- **All 15 pairs are clean.** Slots (2,213 to 3,048), grid, arguments and image bytes match within each pair. In the 13 pairs that differ, the first different token
  is exactly the first one the ban forbids.
- **The reference receipt is reproducible.** Both arms ran twice in this job and gave the same tokens and text, which also equal the earlier jobs.
- All seven results that earlier jobs had with the same settings were reproduced exactly. An explicit ban of 3 equals the unset default on simple_form.
- Guard 200 stopped both leader loops after 200 dots, at 207 and 239 tokens. There were no timeouts and no process errors.

## Provenance

- Private Kaggle CPU kernel `crispembed-qwen3vl-trigram-cpu-1222`, version 1, sent 20:29:23 UTC, seen complete 21:46:36 UTC. The worker took 4,611 s of a
  5,400 s limit. One dispatch, no retry, no GPU. ccache had 2 hits and 201 misses.
- Public base `cb5f1d3b7`, ggml `78f79429f`, lane files from `5f2bd4660`. CLI, weights and CPU model are those of the earlier runs.
- Holdout images matched their SHA-256 pins. Sources: this repository, Wikimedia Commons (public domain) and CORD-v2 (CC BY 4.0, NAVER CLOVA).
- `trigram.json` has hashes, metrics and the first 12 edits, not full texts. The two commands using raw rows require the private worker outputs.

```bash
D=tests/results/ocr-portfolio/qwen3vl/20261222/trigram
python $D/pairs.py                                        # print the tables
python $D/pairs.py --check trigram.jsonl                  # exits 2: the dropped page is missing
python $D/pairs.py --reduce trigram.jsonl receipt.json    # rebuild trigram.json
PYTHONNOUSERSITE=1 python -m unittest discover -s $D
```

## Missing evidence

1. The worker skipped `fr-old-tachard-siam-102` with 369 s left against a 467 s estimate.
2. Whether the original float32 model also loops on dot leaders. This run cannot tell a model property from an effect of Q8_0 or the runtime.
3. Only two leader pages, both downscaled to 1M pixels. Other long repeats, such as ruled lines or empty table cells, were not tested.
4. The receipt_historical label was transcribed by a model reading the image, not by a person. CORD labels cover only annotated fields.
5. Q4_K was not part of this run.

## Next step

Keep the guard enabled. For receipts and invoices without dot leaders, try
`CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM=0` and verify the amounts against the image.
Treat a guard stop as an incomplete page. Test the original model on both dot
leader pages before changing the repeated-token policy.
