# Biblical Hebrew POS

The optional Biblical Hebrew checkpoint improves coarse stem-tag agreement on pointed Jonah from **32.01% to 64.38%**. The second seed reaches 64.20%. Both training runs also improve the unpointed verse score and Modern Hebrew HTB. The existing Hebrew Q8 remains the default. The Biblical score measures a restricted projection of MACULA morphology and is below 95%.

| Q8 checkpoint | Jonah with points / 553 | Jonah without points / 553 | HTB / 8,494 | IAHLT Knesset / 1,844 |
| --- | ---: | ---: | ---: | ---: |
| Released | 177 | 390 | 6,921 | 1,693 |
| Matched control | 158 | 394 | 6,956 | 1,686 |
| Biblical continuation | 356 | 425 | 6,981 | 1,687 |
| Matched control, second seed | 168 | 393 | 6,961 | 1,692 |
| Biblical continuation, second seed | 355 | 422 | 6,977 | 1,694 |

The [first run](hebrew-biblical.json) and [second seed](repeat.json) use sentence resampling with 10,000 paired draws. The first run gains 32.37 points on pointed Jonah, with a 95% interval of +27.33 to +37.29. Its HTB gain is +0.71 points, with an interval of +0.25 to +1.15. Its Knesset change is −0.33 points, with an interval of −0.99 to +0.31. On the second seed, the HTB and pointed Jonah intervals remain above zero, and the Knesset interval includes zero. Raw-text checks use the supplied forms joined into verses and verify exact UTF-8 spans. Untouched original editorial spacing and cantillation remain outside this benchmark.

## What was trained

We pinned 20 chapter files from the MACULA Hebrew Linguistic Datasets. Twelve Genesis chapters supplied training candidates. Ruth supplied development and Jonah supplied evaluation. The [source receipt](he.biblical-source.json) records all revisions, blob IDs and counts. We removed Genesis verses that share a normalized full sentence or five consecutive words with the reserved books, existing POS data, Knesset development or test, HTB test, or a retained training verse. Of 317 eligible Genesis verses, 266 remained with 3,314 written words. The screen cannot rule out textual variants or overlap with the upstream teacher's data.

We used spelling, reference IDs and Open Scriptures morphological tags, omitted cantillation, and created a pointed and an unpointed view of each retained verse. We used one unambiguous stem category on an orthographic word, plus standalone prepositions. We masked words without an unambiguous projection, including verbal participles and ambiguous particles. The 553 scored Jonah targets cover eight coarse categories. Their scores do not establish full UPOS, syntax, or accuracy on Rabbinic or Modern Hebrew.

Both continuations start from the deployed Q8's compact network and use 285 identical primary training steps with the original Hebrew POS rows. The biblical arm also applies an auxiliary loss of weight 0.25 on 72 sampled mini-batches of Genesis. Both arms use the deployed splitter. We export the final update. The two Q8_0 continuations match every one of the 45 reference decisions in the native `crispembed-diff-arabic` precision panel from each seed. The first seed is the published checkpoint.

The Hebrew text is the public-domain Westminster Leningrad Codex. The source credits are MACULA Hebrew Linguistic Datasets, available at [Clear-Bible/macula-hebrew](https://github.com/Clear-Bible/macula-hebrew/), © 2022–2024 Biblica, Inc., and Open Scriptures Hebrew Bible contributors. These annotation layers use [CC BY 4.0](https://github.com/Clear-Bible/macula-hebrew/blob/47db250bd55d0d8577f2a94fba114ef16c35b23c/LICENSE.md). The projection excludes the UBS semantic columns, English glosses and dictionary text. IAHLT Wiki is evaluation-only under the permissive training policy and supplied no data to these fits.

## Try it

Select **Biblical Hebrew** in the [sentence explorer](https://crispstrobe.github.io/CrispEmbed/nlp/#he-biblical) or use the CrispEmbed alias and the standalone GGUF.

```sh
crispembed --nlp he nlp-he-v3-biblical 'וַיְהִי דְבַר יְהוָה אֶל יוֹנָה'
crisp-ar --language he --model he_v3_biblical-q8_0.gguf 'וַיְהִי דְבַר יְהוָה אֶל יוֹנָה'
```

The [model and reports](https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/hebrew-biblical) include the checksum and source receipts.

## Reproduce

Follow the [hosted continuation setup](../../../../tools/nlp/V3.md) for the hash-pinned `he.soft.jsonl`, `he.split.pt`, v2 F32 base, native tools in `build`, and shipped `baseline/he.gguf`. Fetch the Knesset and HTB source files to `data`.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp OMP_NUM_THREADS=1
python tools/nlp/fetch_ud.py iahlt-knesset data
python tools/nlp/fetch_ud.py he_htb data
python tools/nlp/hebrew_biblical_source.py
python tools/nlp/hebrew_biblical_pos.py
bash tools/nlp/eval_hebrew_biblical.sh control biblical
python tools/nlp/report_hebrew_biblical.py
```

Run the last three commands in a fresh workspace for seed 281229 and pass `--seed 281229` to the two Python programs that train or score the continuation.
